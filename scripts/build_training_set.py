"""Step 3 of the data pipeline: assemble the train / validation / test files.

    python scripts/build_training_set.py

Inputs:  data/generated/pairs.jsonl (step 2), DaLAJ-GED from Superlim 2, the organisers' toy data.
Outputs (data/generated/):
  train.jsonl       synthetic pairs resampled to the toy length distribution + DaLAJ-GED train
  validation.jsonl  2% of synthetic groups + DaLAJ-GED dev (model selection)
  test_dalaj.jsonl  DaLAJ-GED test (transfer to real learner errors)
"""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from grammaticality.error_generation import SCORE_BY_ERRORS
from grammaticality.io import read_jsonl, write_jsonl
from grammaticality.sources import DALAJ, iter_dalaj_pairs
from grammaticality.text import length_bin, target_length_shares

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/generated"


def resample_groups(groups: dict[str, list[dict]], shares: dict[int, float], rng: random.Random) -> list[str]:
    """Keep as many groups as possible while matching `shares` (by length of the clean text)."""
    by_bin = defaultdict(list)
    for gid, rows in groups.items():
        clean = next(r for r in rows if r["label"] == "good")
        by_bin[length_bin(clean["text"])].append(gid)
    # The scarcest bin relative to its target share limits the total size.
    total = min(len(by_bin[b]) / s for b, s in shares.items() if s > 0)
    kept = []
    for b, s in shares.items():
        kept += rng.sample(sorted(by_bin[b]), k=min(len(by_bin[b]), round(total * s)))
    return kept


def dalaj_rows(split: str) -> list[dict]:
    rows = []
    for p in iter_dalaj_pairs(split):
        meta = {"group": p.pair_id, "source": DALAJ.name, "license": DALAJ.license}
        rows.append({"id": p.pair_id, "text": p.correct, "score": SCORE_BY_ERRORS[0],
                     "label": "good", "errors": [], **meta})
        rows.append({"id": f"{p.pair_id}-c", "text": p.incorrect.strip(), "score": SCORE_BY_ERRORS[1],
                     "label": "poor", "errors": [f"learner error ({p.error_label})"], **meta})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, default=OUT / "pairs.jsonl")
    parser.add_argument("--val-share", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    groups = defaultdict(list)
    for r in read_jsonl(args.pairs):
        groups[r["group"]].append(r)
    groups = {g: rows for g, rows in groups.items() if len(rows) == 2}  # only complete pairs

    shares = target_length_shares(read_jsonl(REPO / "data/train.jsonl"))
    kept = resample_groups(groups, shares, rng)
    rng.shuffle(kept)
    n_val = round(len(kept) * args.val_share)
    synthetic_val = [r for g in kept[:n_val] for r in groups[g]]
    synthetic_train = [r for g in kept[n_val:] for r in groups[g]]

    train = synthetic_train + dalaj_rows("train")
    validation = synthetic_val + dalaj_rows("dev")
    test_dalaj = dalaj_rows("test")
    rng.shuffle(train)

    for name, rows in [("train", train), ("validation", validation), ("test_dalaj", test_dalaj)]:
        write_jsonl(OUT / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} rows, {dict(Counter(r['source'] for r in rows))}")
    print(f"Synthetic groups kept after length resampling: {len(kept)} of {len(groups)}")
    words = sorted(len(r["text"].split()) for r in synthetic_train)
    print(f"Synthetic train length: median {words[len(words) // 2]}, p90 {words[int(0.9 * len(words))]} words")


if __name__ == "__main__":
    main()
