"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl

Each input line is {"id": ..., "text": "..."}; each output line is {"id": ..., "score": float}.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # works without `pip install -e .`

from grammaticality.io import read_jsonl, write_jsonl  # noqa: E402
from grammaticality.model import load_model, score_texts  # noqa: E402

# Hugging Face model ID of the submitted model (a local checkpoint folder also works).
DEFAULT_MODEL = str(Path(__file__).resolve().parent / "checkpoints/modernbert-base/best")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local folder")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    tokenizer, model = load_model(args.model)
    scores = score_texts([r["text"] for r in rows], tokenizer, model, batch_size=args.batch_size)
    write_jsonl(args.output, ({"id": r["id"], "score": float(s)} for r, s in zip(rows, scores)))


if __name__ == "__main__":
    main()
