"""Grammaticality scores for Swedish texts, from 0 (ungrammatical) to 1 (well-formed).

    python predict.py --input test.jsonl --output scores.jsonl

Reads one {"id", "text"} object per line and writes one {"id", "score"} object per line, in the
same order. The fine-tuned KB-BERT model is downloaded from the Hugging Face Hub on the first run.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # works without `pip install -e .`

from grammaticality.inference import load_scorer  # noqa: E402
from grammaticality.io import read_jsonl, write_jsonl  # noqa: E402

# The submitted model on the Hugging Face Hub, pinned to an exact upload.
DEFAULT_MODEL = "fault9/swedish-grammaticality-kb-bert"
DEFAULT_REVISION = "074570cc8cd2cb39681682dcd67f3c73e8e54093"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local folder")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="model commit hash (ignored for a local folder)")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    scorer = load_scorer(args.model, args.revision)
    scores = scorer.score([r.get("text") or "" for r in rows], batch_size=args.batch_size)
    write_jsonl(args.output, ({"id": r["id"], "score": float(s)} for r, s in zip(rows, scores, strict=True)))


if __name__ == "__main__":
    main()
