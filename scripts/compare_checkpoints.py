"""Compare trained checkpoints on the evaluation sets, as a Markdown table.

    python scripts/compare_checkpoints.py checkpoints/modernbert-base/best checkpoints/ablation-*/best

Sets: toy train (also used for selection), held-out synthetic pairs, DaLAJ-GED test and ScaLA-sv
test. The toy test set is left out; it is only used for final numbers via evaluate.py.
"""

import argparse
from pathlib import Path

import torch

from grammaticality.io import read_jsonl
from grammaticality.metrics import pair_accuracy, score_predictions
from grammaticality.model import load_model, score_texts
from grammaticality.sources import load_scala_test

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()

    validation = read_jsonl(REPO / "data/generated/validation.jsonl")
    sets = {
        "toy train": read_jsonl(REPO / "data/train.jsonl"),
        "synthetic val": [r for r in validation if r["source"] != "dalaj"],
        "DaLAJ test": read_jsonl(REPO / "data/generated/test_dalaj.jsonl"),
        "ScaLA test": load_scala_test(),
    }
    header = ["checkpoint"] + [f"{name} {m}" for name in sets for m in ("Spearman", "AUC", "pair acc")]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for ckpt in args.checkpoints:
        tokenizer, model = load_model(str(ckpt))
        cells = [ckpt.parent.name]
        for rows in sets.values():
            scores = score_texts([r["text"] for r in rows], tokenizer, model)
            m = score_predictions([r["score"] for r in rows], [r["label"] for r in rows], scores)
            cells += [f"{m['spearman']:.3f}", f"{m['roc_auc']:.3f}", f"{pair_accuracy(rows, scores):.3f}"]
        print("| " + " | ".join(cells) + " |", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
