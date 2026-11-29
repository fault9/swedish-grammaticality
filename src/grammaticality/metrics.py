"""The two metrics the organisers report: Spearman correlation and ROC-AUC."""

from collections.abc import Sequence

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def score_predictions(gold_scores: Sequence[float], gold_labels: Sequence[str],
                      predicted: Sequence[float]) -> dict[str, float]:
    """Spearman against the gold scores, ROC-AUC against the good/poor labels."""
    return {
        "spearman": float(spearmanr(gold_scores, predicted).correlation),
        "roc_auc": float(roc_auc_score([label == "good" for label in gold_labels], predicted)),
    }
