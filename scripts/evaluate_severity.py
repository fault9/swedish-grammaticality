r"""Evaluate the severity-label experiment (A: count, B: gravity, C: toy severities).

    python scripts/evaluate_severity.py

The checkpoints come from training on relabelled copies of the v2 training set, for each seed S in
13, 14, 15 and each scheme (gravity, toyf0 = toy severities from fold 0, toyf1 = from fold 1):

    python scripts/relabel_by_severity.py --scheme gravity \
        --input data/generated --output data/generated/relabelled/gravity
    python scripts/train.py --seed S --out checkpoints/severity/gravity-sS \
        --train data/generated/relabelled/gravity/train.jsonl \
        --validation data/generated/relabelled/gravity/validation.jsonl

A is the count-labelled v2 model trained with the same seeds (A_CHECKPOINTS).

Toy metrics are averaged over the two halves of the toy training set (toy_fold); models whose
labels were estimated on one half are scored on the other. "poor rho" is Spearman among texts
with errors only.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from grammaticality.inference import load_scorer
from grammaticality.io import read_jsonl
from grammaticality.metrics import score_predictions
from grammaticality.severity import toy_fold
from grammaticality.sources import load_scala_test

REPO = Path(__file__).resolve().parents[1]

SEEDS = (13, 14, 15)
A_CHECKPOINTS = {13: "checkpoints/kb-bert-base-v2/best", 14: "checkpoints/seeds/kb-v2-s14/best",
                 15: "checkpoints/seeds/kb-v2-s15/best"}
# condition -> per seed, a list of (checkpoint, toy folds it is scored on).
CONDITIONS = {
    "A count": [[(REPO / A_CHECKPOINTS[s], [0, 1])] for s in SEEDS],
    "B gravity": [[(REPO / f"checkpoints/severity/gravity-s{s}/best_toy", [0, 1])] for s in SEEDS],
    "C toy (cross-fitted)": [[(REPO / f"checkpoints/severity/toyf0-s{s}/best_toy", [1]),
                              (REPO / f"checkpoints/severity/toyf1-s{s}/best_toy", [0])] for s in SEEDS],
}


def toy_metrics(rows: list[dict], scores: np.ndarray) -> dict[str, float]:
    y = np.array([r["score"] for r in rows])
    good = np.array([r["label"] == "good" for r in rows])
    m = score_predictions(y, [r["label"] for r in rows], scores)
    return {"toy rho": m["spearman"], "toy AUC": m["roc_auc"], "poor rho": spearmanr(scores[~good], y[~good])[0]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    toy = read_jsonl(REPO / "data/train.jsonl")
    folds = {k: [r for r in toy if toy_fold(r["group"]) == k] for k in (0, 1)}
    dalaj = read_jsonl(REPO / "data/generated/test_dalaj.jsonl")
    scala = load_scala_test()
    columns = ["toy rho", "toy AUC", "poor rho", "DaLAJ rho", "ScaLA AUC"]
    print("| condition | " + " | ".join(columns) + " |\n|---|" + "---|" * len(columns))
    for name, seeds in CONDITIONS.items():
        per_seed = []
        for runs in seeds:
            m = {c: [] for c in columns}
            for ckpt, toy_folds in runs:
                scorer = load_scorer(str(ckpt))
                for k in toy_folds:
                    for key, value in toy_metrics(folds[k], scorer.score([r["text"] for r in folds[k]])).items():
                        m[key].append(value)
                d = scorer.score([r["text"] for r in dalaj])
                m["DaLAJ rho"].append(spearmanr(d, [r["score"] for r in dalaj])[0])
                s = scorer.score([r["text"] for r in scala])
                m["ScaLA AUC"].append(roc_auc_score([r["label"] == "good" for r in scala], s))
            per_seed.append({c: float(np.mean(v)) for c, v in m.items()})
        cells = [f"{np.mean([p[c] for p in per_seed]):.3f} ± {np.std([p[c] for p in per_seed], ddof=1):.3f}"
                 for c in columns]
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
