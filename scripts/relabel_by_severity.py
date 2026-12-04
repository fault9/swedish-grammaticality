r"""Rewrite the target scores of a built training set under a severity labelling scheme.

    python scripts/relabel_by_severity.py --scheme toy --fold 0 \
        --input data/generated --output data/generated/relabelled/toyf0

Only the "score" field changes; texts, pairs and splits stay identical. With --scheme toy, the
per-type severities are estimated from the toy training set, or from one half of it (--fold 0
or 1, split by group) so the other half can evaluate the labels without leakage.
"""

import argparse
import json
from pathlib import Path

from grammaticality.io import read_jsonl, write_jsonl
from grammaticality.severity import target_score, toy_fold, toy_severity

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scheme", choices=["count", "gravity", "toy"], required=True)
    parser.add_argument("--fold", type=int, choices=[0, 1], default=None,
                        help="estimate toy severities from this half of the toy training set only")
    parser.add_argument("--input", type=Path, default=REPO / "data/generated")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    severity = None
    if args.scheme == "toy":
        toy = read_jsonl(REPO / "data/train.jsonl")
        if args.fold is not None:
            toy = [r for r in toy if toy_fold(r["group"]) == args.fold]
        severity = toy_severity(toy)
        print(json.dumps({t: round(s, 3) for t, s in sorted(severity.items(), key=lambda kv: kv[1])},
                         indent=1, ensure_ascii=False))

    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        rows = read_jsonl(args.input / f"{split}.jsonl")
        for row in rows:
            row["score"] = target_score(row["errors"], args.scheme, severity)
        write_jsonl(args.output / f"{split}.jsonl", rows)
        print(f"{split}: {len(rows)} rows -> {args.output / f'{split}.jsonl'}")


if __name__ == "__main__":
    main()
