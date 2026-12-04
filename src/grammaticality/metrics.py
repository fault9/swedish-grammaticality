"""The organisers' metrics (Spearman, ROC-AUC) and pair accuracy."""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def score_predictions(gold_scores: Sequence[float], gold_labels: Sequence[str],
                      predicted: Sequence[float]) -> dict[str, float]:
    """Spearman against the gold scores, ROC-AUC against the good/poor labels."""
    return {
        "spearman": float(spearmanr(gold_scores, predicted).correlation),
        "roc_auc": float(roc_auc_score([label == "good" for label in gold_labels], predicted)),
    }


def pair_accuracy(rows: list[dict], scores: Sequence[float]) -> float:
    """Share of pairs where the clean text scores above its copy with errors (nan if no pairs)."""
    by_group = defaultdict(dict)
    for r, s in zip(rows, scores, strict=True):
        if "group" in r:
            by_group[r["group"]][r["label"]] = s
    pairs = [g for g in by_group.values() if "good" in g and "poor" in g]
    return float(np.mean([g["good"] > g["poor"] for g in pairs])) if pairs else float("nan")
