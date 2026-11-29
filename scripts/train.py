"""Fine-tune a Swedish encoder to score grammaticality.

    python scripts/train.py --model AI-Sweden-Models/ModernBERT-base --out checkpoints/modernbert-base

Loss = BCE(sigmoid(logit), target score) + rank_weight * pairwise logistic loss, where every
clean text should score above its own copy with errors. The ranking term matches the evaluation
metrics (Spearman, ROC-AUC), which only care about order. Batches are built from whole groups,
so both members of a pair are always in the same batch.

The checkpoint with the best Spearman + ROC-AUC on the organisers' toy training set is kept.
"""

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup, set_seed

from grammaticality.io import read_jsonl
from grammaticality.metrics import score_predictions
from grammaticality.model import MAX_LENGTH, load_model, pick_device, score_texts

REPO = Path(__file__).resolve().parents[1]


def group_batches(rows: list[dict], groups_per_batch: int, rng: random.Random) -> list[list[dict]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    return [[r for k in keys[i:i + groups_per_batch] for r in groups[k]]
            for i in range(0, len(keys), groups_per_batch)]


def pairwise_loss(logits: torch.Tensor, batch: list[dict]) -> torch.Tensor:
    """Mean of log(1 + exp(-(logit_good - logit_poor))) over the pairs in the batch."""
    index = defaultdict(dict)
    for i, r in enumerate(batch):
        index[r["group"]][r["label"]] = i
    pairs = [(g["good"], g["poor"]) for g in index.values() if "good" in g and "poor" in g]
    if not pairs:
        return logits.new_zeros(())
    good, poor = map(list, zip(*pairs))
    return F.softplus(logits[poor] - logits[good]).mean()


def pair_accuracy(rows: list[dict], scores: np.ndarray) -> float:
    """Share of pairs where the clean text scores higher than its copy with errors."""
    by_group = defaultdict(dict)
    for r, s in zip(rows, scores):
        by_group[r["group"]][r["label"]] = s
    pairs = [g for g in by_group.values() if "good" in g and "poor" in g]
    return float(np.mean([g["good"] > g["poor"] for g in pairs])) if pairs else float("nan")


def evaluate(tokenizer, model, eval_sets: dict[str, list[dict]]) -> dict[str, float]:
    metrics = {}
    for name, rows in eval_sets.items():
        scores = score_texts([r["text"] for r in rows], tokenizer, model)
        result = score_predictions([r["score"] for r in rows], [r["label"] for r in rows], scores)
        metrics.update({f"{name}/{k}": v for k, v in result.items()})
        if any("group" in r for r in rows):
            metrics[f"{name}/pair_acc"] = pair_accuracy(rows, scores)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="AI-Sweden-Models/ModernBERT-base")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=REPO / "data/generated/train.jsonl")
    parser.add_argument("--validation", type=Path, default=REPO / "data/generated/validation.jsonl")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--groups-per-batch", type=int, default=32, help="pairs per batch (2x texts)")
    parser.add_argument("--rank-weight", type=float, default=1.0)
    parser.add_argument("--warmup", type=float, default=0.05, help="share of steps")
    parser.add_argument("--eval-every", type=int, default=500, help="steps")
    parser.add_argument("--sources", default=None,
                        help="comma-separated training sources to keep, e.g. 'dalaj' (default: all)")
    parser.add_argument("--upsample", default=None,
                        help="repeat a source's pairs N times per epoch, e.g. 'dalaj=2'")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    set_seed(args.seed)  # python, numpy, torch
    rng = random.Random(args.seed)
    device = pick_device()
    tokenizer, model = load_model(args.model, device, for_training=True)

    train_rows = read_jsonl(args.train)
    if args.sources:
        keep = set(args.sources.split(","))
        train_rows = [r for r in train_rows if r["source"] in keep]
    if args.upsample:
        source, times = args.upsample.split("=")
        extra = [{**r, "group": f"{r['group']}#{k}"}  # copies are separate groups in the batching
                 for k in range(1, int(times)) for r in train_rows if r["source"] == source]
        train_rows += extra
    validation = read_jsonl(args.validation)
    eval_sets = {
        "toy": read_jsonl(REPO / "data/train.jsonl"),  # closest to the organisers' test data
        "val_synthetic": [r for r in validation if r["source"] != "dalaj"],
        "val_dalaj": [r for r in validation if r["source"] == "dalaj"],
    }

    steps_per_epoch = math.ceil(len({r["group"] for r in train_rows}) / args.groups_per_batch)
    total_steps = int(steps_per_epoch * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    with open(args.out / "log.jsonl", "w", encoding="utf-8") as log:
        best, step, start = -math.inf, 0, time.time()
        print(f"{total_steps} steps on {device}, {len(train_rows)} training rows")

        model.train()
        while step < total_steps:
            for batch in group_batches(train_rows, args.groups_per_batch, rng):
                enc = tokenizer([r["text"] for r in batch], padding=True, truncation=True,
                                max_length=MAX_LENGTH, return_tensors="pt").to(device)
                targets = torch.tensor([r["score"] for r in batch], device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(**enc).logits.squeeze(-1).float()
                bce = F.binary_cross_entropy_with_logits(logits, targets)
                rank = pairwise_loss(logits, batch)
                loss = bce + args.rank_weight * rank
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % 50 == 0:
                    print(f"step {step}/{total_steps}  loss {loss.item():.4f} (bce {bce.item():.4f}, "
                          f"rank {rank.item():.4f})  {time.time() - start:.0f}s", flush=True)
                if step % args.eval_every == 0 or step == total_steps:
                    metrics = {"step": step, **evaluate(tokenizer, model, eval_sets)}
                    log.write(json.dumps(metrics) + "\n")
                    log.flush()
                    selection = metrics["toy/spearman"] + metrics["toy/roc_auc"]
                    print("  " + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items() if k != "step"))
                    if selection > best:
                        best = selection
                        model.save_pretrained(args.out / "best")
                        tokenizer.save_pretrained(args.out / "best")
                        (args.out / "best" / "metrics.json").write_text(json.dumps(metrics, indent=2))
                        print(f"  saved new best (toy spearman + auc = {selection:.3f})")
                if step >= total_steps:
                    break


if __name__ == "__main__":
    main()
