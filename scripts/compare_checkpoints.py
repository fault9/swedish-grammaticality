"""Compare trained checkpoints on the evaluation sets, as a Markdown table.

    python scripts/compare_checkpoints.py checkpoints/modernbert-base/best checkpoints/ablation-*/best

Sets: the organisers' toy training set (also used for checkpoint selection, so slightly
optimistic), held-out synthetic pairs, and the DaLAJ-GED test set (real learner errors).
The toy test set is deliberately left out: it is reserved for final numbers via evaluate.py.
"""

import argparse
import sys
from pathlib import Path

import torch

from grammaticality.io import read_jsonl
from grammaticality.metrics import score_predictions
from grammaticality.model import load_model, score_texts

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train import pair_accuracy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()

    validation = read_jsonl(REPO / "data/generated/validation.jsonl")
    sets = {
        "toy train": read_jsonl(REPO / "data/train.jsonl"),
        "synthetic val": [r for r in validation if r["source"] != "dalaj"],
        "DaLAJ test": read_jsonl(REPO / "data/generated/test_dalaj.jsonl"),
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
