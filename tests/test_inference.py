"""The plain-PyTorch BERT scorer must match transformers' BertForSequenceClassification."""

import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from grammaticality.inference import BertScorer, is_single_logit_bert, load_scorer, resolve_model_dir  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import DEFAULT_MODEL, DEFAULT_REVISION  # noqa: E402


@pytest.fixture(scope="module")
def tiny_bert():
    torch.manual_seed(0)
    config = transformers.BertConfig(vocab_size=50, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                     intermediate_size=64, max_position_embeddings=64, num_labels=1)
    return transformers.BertForSequenceClassification(config).eval()


def test_logits_match_transformers_with_padding(tiny_bert):
    scorer = BertScorer(tiny_bert.state_dict(), tiny_bert.config.to_dict())
    ids = torch.randint(1, 50, (3, 10))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0  # padded rows must give the same logits as unpadded ones
    mask[2, 3:] = 0
    ids[mask == 0] = 0
    expected = tiny_bert(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
    torch.testing.assert_close(scorer.logits(ids, mask), expected, atol=1e-5, rtol=1e-4)


def test_only_single_logit_bert_uses_the_fast_path(tiny_bert):
    assert is_single_logit_bert(tiny_bert.config.to_dict())
    assert not is_single_logit_bert({"model_type": "modernbert", "id2label": {"0": "LABEL_0"}})
    assert not is_single_logit_bert({"model_type": "bert", "id2label": {"0": "a", "1": "b"}})


def test_submitted_model_scores_match_transformers():
    """The submitted model (downloaded from the Hub, or the local cache) scores the same both ways."""
    from grammaticality.model import load_model, score_texts

    model_dir = str(resolve_model_dir(DEFAULT_MODEL, DEFAULT_REVISION))
    texts = ["Kommunen har beslutat att bygga en ny förskola.", "Igår jag gick till affären.", "Hej!"]
    device = torch.device("cpu")
    tokenizer, model = load_model(model_dir, device)
    expected = score_texts(texts, tokenizer, model)
    actual = load_scorer(model_dir, device=device).score(texts)
    assert actual == pytest.approx(expected, abs=1e-4)
