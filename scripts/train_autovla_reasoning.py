"""Ablation: slow-thinking CoT vs zero-reasoning, on REAL nuPlan.

Closes the #2 gap vs AutoVLA: its core idea is *reasoning then action in one
autoregressive stream*. Here the model emits a coarse **maneuver plan** (R
maneuver tokens: longitudinal x lateral) before decoding the action tokens.
Trains with/without reasoning on identical data/seed, reports open-loop ADE/FDE,
plus the maneuver-prediction accuracy (is the emitted plan meaningful?).

    python scripts/train_autovla_reasoning.py --device mps --epochs 4
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.nuplan_real import DEFAULT_NUPLAN_DIR, NuPlanRealDataset, collate_nuplan
from driving_e2e_vla.evaluation.autovla_eval import evaluate_autovla
from driving_e2e_vla.models.autovla import ManeuverTokenizer
from driving_e2e_vla.training.autovla_sft import train_autovla
from driving_e2e_vla.training.sft import move_batch, pick_device


@torch.no_grad()
def maneuver_accuracy(model, dataset, device, batch_size=256) -> float:
    dev = pick_device(device)
    model = model.to(dev).eval()
    tok = ManeuverTokenizer(model.cfg)
    correct = total = 0
    for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=collate_nuplan):
        batch = move_batch(batch, dev)
        model.predict(batch)
        gt = tok.derive(batch["future"])
        correct += (model.last_maneuvers == gt).sum().item()
        total += gt.numel()
    return correct / max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--train-size", type=int, default=None)
    ap.add_argument("--val-size", type=int, default=None)
    ap.add_argument("--data-dir", default=str(DEFAULT_NUPLAN_DIR))
    args = ap.parse_args()

    cfg0 = AutoVLAConfig()
    train_ds = NuPlanRealDataset(cfg0, "train", args.data_dir, limit=args.train_size)
    val_ds = NuPlanRealDataset(cfg0, "val", args.data_dir, vocab=train_ds.vocab, limit=args.val_size)
    print(f"REAL nuPlan  train={len(train_ds)}  val={len(val_ds)}  "
          f"instr_vocab={len(train_ds.vocab)}\n")
    print("ablation: zero-reasoning vs slow-thinking CoT (identical data/seed)\n")

    rows = []
    for use_reasoning in (False, True):
        cfg = AutoVLAConfig(epochs=args.epochs, use_reasoning=use_reasoning)
        model, _ = train_autovla(cfg, train_ds, device=args.device, verbose=False)
        m = evaluate_autovla(model, val_ds, device=args.device)
        tag = "slow-thinking (CoT)" if use_reasoning else "zero-reasoning"
        extra = ""
        if use_reasoning:
            acc = maneuver_accuracy(model, val_ds, args.device)
            extra = f"  maneuver_acc={acc:.3f}"
        rows.append((tag, m))
        print(f"  {tag:22s}  ADE={m['ade']:.3f}  FDE={m['fde']:.3f}  (n={int(m['n'])}){extra}")

    base, cot = rows[0][1], rows[1][1]
    dade = (base["ade"] - cot["ade"]) / base["ade"] * 100
    print(f"\nCoT vs zero-reasoning: ADE {base['ade']:.3f} -> {cot['ade']:.3f} "
          f"({dade:+.1f}%)   FDE {base['fde']:.3f} -> {cot['fde']:.3f}")


if __name__ == "__main__":
    main()
