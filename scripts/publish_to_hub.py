"""Publish the trained model and the training data to the Hugging Face Hub.

    python scripts/publish_to_hub.py --checkpoint checkpoints/seeds/kb-v2-s14/best

Needs a Hugging Face login (`hf auth login`). Repositories are created private; make them public
on the Hub when ready. The model weights are stored in bfloat16, which halves the download and
gives the same scores on GPU (predict.py runs in bfloat16 there anyway). Prints the commit hash of
each upload, to pin in predict.py.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[1]
DATA_FILES = ("train.jsonl", "validation.jsonl", "test_dalaj.jsonl", "clean.jsonl")
MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")


def card(template: str, **fields: str) -> str:
    text = (REPO / "hub" / template).read_text(encoding="utf-8")
    for key, value in fields.items():
        text = text.replace("{" + key + "}", value)
    return text


def export_model(checkpoint: Path, out: Path, readme: str) -> None:
    for name in MODEL_FILES:
        shutil.copy(checkpoint / name, out / name)
    weights = {k: v.to(torch.bfloat16).contiguous() for k, v in load_file(checkpoint / "model.safetensors").items()}
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    config["dtype"] = "bfloat16"
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-id", default="fault9/swedish-grammaticality-kb-bert")
    parser.add_argument("--dataset-id", default="fault9/swedish-grammaticality-pairs")
    parser.add_argument("--github-url", default="https://github.com/fault9/swedish-grammaticality")
    parser.add_argument("--data-dir", type=Path, default=REPO / "data/generated")
    args = parser.parse_args()

    api = HfApi()
    ids = {"model_id": args.model_id, "dataset_id": args.dataset_id, "github_url": args.github_url}

    api.create_repo(args.dataset_id, repo_type="dataset", private=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in DATA_FILES:
            shutil.copy(args.data_dir / name, tmp / name)
        (tmp / "README.md").write_text(card("dataset_card.md", **ids), encoding="utf-8")
        commit = api.upload_folder(repo_id=args.dataset_id, repo_type="dataset", folder_path=tmp,
                                   commit_message="Upload training data")
    print(f"dataset {args.dataset_id} @ {commit.oid}")

    api.create_repo(args.model_id, private=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        export_model(args.checkpoint, Path(tmp), card("model_card.md", **ids))
        commit = api.upload_folder(repo_id=args.model_id, folder_path=tmp, commit_message="Upload model")
    print(f"model {args.model_id} @ {commit.oid}")


if __name__ == "__main__":
    main()
