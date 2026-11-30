"""Fast-starting inference: a BERT scorer in plain PyTorch.

Importing transformers' model code takes several seconds (it pulls in torch.distributed,
torch._dynamo, sympy and scipy), which is most of predict.py's run time on small inputs. A
fine-tuned BertForSequenceClassification checkpoint is just three files (config.json,
model.safetensors, tokenizer.json), so this module reads them directly and runs the same forward
pass with torch, safetensors and tokenizers only. tests/test_inference.py checks that it gives
the same logits as transformers. Other architectures fall back to the transformers code in model.py.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

MAX_LENGTH = 192  # tokens; the toy data's longest text is ~45 tokens, long passages ~120


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def length_sorted_batches(texts: Sequence[str], batch_size: int) -> list[np.ndarray]:
    """Indices of `texts` in batches of similar length, so each batch needs little padding."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


class BertScorer:
    """BertForSequenceClassification with one output; score = sigmoid(logit)."""

    def __init__(self, weights: dict[str, torch.Tensor], config: dict, tokenizer=None):
        self.n_layers = config["num_hidden_layers"]
        self.n_heads = config["num_attention_heads"]
        self.eps = config["layer_norm_eps"]
        self.tokenizer = tokenizer
        self.w = dict(weights)
        for i in range(self.n_layers):  # one matmul for query, key and value
            p = f"bert.encoder.layer.{i}.attention.self."
            for part in ("weight", "bias"):
                self.w[f"{p}qkv.{part}"] = torch.cat([self.w.pop(f"{p}{n}.{part}") for n in ("query", "key", "value")])
        self.device = self.w["classifier.weight"].device

    @classmethod
    def from_dir(cls, model_dir: Path, device: torch.device, dtype: torch.dtype) -> "BertScorer":
        from tokenizers import Tokenizer

        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        weights = load_file(model_dir / "model.safetensors", device=str(device))
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tokenizer.enable_truncation(MAX_LENGTH)
        pad_id = config["pad_token_id"]
        tokenizer.enable_padding(pad_id=pad_id, pad_token=tokenizer.id_to_token(pad_id))
        return cls({k: v.to(dtype) for k, v in weights.items()}, config, tokenizer)

    def _linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.linear(x, self.w[f"{name}.weight"], self.w[f"{name}.bias"])

    def _layer_norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], self.w[f"{name}.weight"], self.w[f"{name}.bias"], self.eps)

    @torch.inference_mode()
    def logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        w = self.w
        batch, length = input_ids.shape
        x = (w["bert.embeddings.word_embeddings.weight"][input_ids]
             + w["bert.embeddings.position_embeddings.weight"][:length]
             + w["bert.embeddings.token_type_embeddings.weight"][0])
        x = self._layer_norm(x, "bert.embeddings.LayerNorm")
        mask = attention_mask.bool()[:, None, None, :]  # padding positions are never attended to
        for i in range(self.n_layers):
            p = f"bert.encoder.layer.{i}."
            q, k, v = (self._linear(x, p + "attention.self.qkv")
                       .view(batch, length, 3, self.n_heads, -1).permute(2, 0, 3, 1, 4))
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(batch, length, -1)
            x = self._layer_norm(x + self._linear(attn, p + "attention.output.dense"), p + "attention.output.LayerNorm")
            h = F.gelu(self._linear(x, p + "intermediate.dense"))
            x = self._layer_norm(x + self._linear(h, p + "output.dense"), p + "output.LayerNorm")
        pooled = torch.tanh(self._linear(x[:, 0], "bert.pooler.dense"))
        return self._linear(pooled, "classifier").squeeze(-1).float()

    def score(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        scores = np.empty(len(texts), dtype=np.float32)
        for idx in length_sorted_batches(texts, batch_size):
            encodings = self.tokenizer.encode_batch([texts[i] for i in idx])
            ids = torch.tensor([e.ids for e in encodings], device=self.device)
            mask = torch.tensor([e.attention_mask for e in encodings], device=self.device)
            scores[idx] = torch.sigmoid(self.logits(ids, mask)).cpu().numpy()
        return scores


class TransformersScorer:
    """Any other architecture, through transformers (slower to start)."""

    def __init__(self, model_dir: Path, device: torch.device):
        from grammaticality.model import load_model

        self.tokenizer, self.model = load_model(str(model_dir), device)

    def score(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        from grammaticality.model import score_texts

        return score_texts(texts, self.tokenizer, self.model, batch_size=batch_size)


def resolve_model_dir(name_or_path: str, revision: str | None = None) -> Path:
    """A local checkpoint folder, or a Hugging Face model ID downloaded to the local cache."""
    if Path(name_or_path).is_dir():
        return Path(name_or_path)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name_or_path, revision=revision, allow_patterns=["*.json", "*.safetensors"]))


def is_single_logit_bert(config: dict) -> bool:
    return config.get("model_type") == "bert" and len(config.get("id2label", {})) == 1


def load_scorer(name_or_path: str, revision: str | None = None, device: torch.device | None = None):
    """The fastest available scorer for a checkpoint: plain-PyTorch BERT, else transformers."""
    device = device or pick_device()
    model_dir = resolve_model_dir(name_or_path, revision)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if is_single_logit_bert(config):
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        return BertScorer.from_dir(model_dir, device, dtype)
    return TransformersScorer(model_dir, device)
