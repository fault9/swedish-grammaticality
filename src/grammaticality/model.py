"""The scoring model: a Swedish encoder with a single-logit head; score = sigmoid(logit).

Loaded through transformers: used for training, validation and analysis, and by predict.py
for checkpoints that are not BERT (BERT checkpoints use the faster inference.py).
"""

from collections.abc import Sequence

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from grammaticality.inference import MAX_LENGTH, length_sorted_batches, pick_device


def load_model(name_or_path: str, device: torch.device | None = None,
               for_training: bool = False) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    device = device or pick_device()
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    dtype = torch.float32 if for_training or device.type == "cpu" else torch.bfloat16
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1, dtype=dtype)
    model.to(device)
    if not for_training:
        model.eval()
    return tokenizer, model


@torch.inference_mode()
def score_texts(texts: Sequence[str], tokenizer: PreTrainedTokenizerBase, model: PreTrainedModel,
                batch_size: int = 128, max_length: int = MAX_LENGTH) -> np.ndarray:
    """Scores in [0, 1], one per text, in input order.

    Texts are batched in order of length so each batch needs little padding.
    """
    was_training = model.training
    model.eval()
    scores = np.empty(len(texts), dtype=np.float32)
    for idx in length_sorted_batches(texts, batch_size):
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt").to(model.device)
        logits = model(**enc).logits.squeeze(-1).float()
        scores[idx] = torch.sigmoid(logits).cpu().numpy()
    model.train(was_training)
    return scores
