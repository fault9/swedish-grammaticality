from grammaticality.io import read_jsonl, write_jsonl
from grammaticality.metrics import score_predictions


def test_jsonl_roundtrip_keeps_swedish_characters(tmp_path):
    rows = [{"id": 1, "text": "Får jag åka hem nu?"}, {"id": 2, "text": "Ödet är ett märkligt ting."}]
    path = tmp_path / "sub" / "rows.jsonl"
    assert write_jsonl(path, rows) == 2
    assert read_jsonl(path) == rows
    assert "Får" in path.read_text(encoding="utf-8")  # not escaped as å


def test_perfect_ranking_scores_one():
    result = score_predictions([0.1, 0.5, 0.9], ["poor", "poor", "good"], [0.2, 0.4, 0.8])
    assert result == {"spearman": 1.0, "roc_auc": 1.0}
