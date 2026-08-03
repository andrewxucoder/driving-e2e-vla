"""Train the AutoVLA model on REAL nuPlan and report open-loop ADE/FDE.

    python scripts/train_autovla_nuplan.py --epochs 4 --train-size 90000 --val-size 10000

Pass ``--data-dir`` to a prepared cache containing ``train.pt`` and ``val.pt``.
"""

from __future__ import annotations

import argparse

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.nuplan_real import DEFAULT_NUPLAN_DIR, NuPlanRealDataset
from driving_e2e_vla.evaluation.autovla_eval import evaluate_autovla
from driving_e2e_vla.training.autovla_sft import train_autovla


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--train-size", type=int, default=None, help="limit train samples")
    ap.add_argument("--val-size", type=int, default=None, help="limit val samples")
    ap.add_argument("--data-dir", default=str(DEFAULT_NUPLAN_DIR))
    args = ap.parse_args()

    cfg = AutoVLAConfig(epochs=args.epochs)
    train_ds = NuPlanRealDataset(cfg, "train", args.data_dir, limit=args.train_size)
    val_ds = NuPlanRealDataset(cfg, "val", args.data_dir, vocab=train_ds.vocab, limit=args.val_size)
    print(f"train={len(train_ds)}  val={len(val_ds)}  instr_vocab={len(train_ds.vocab)}  "
          f"action_vocab={cfg.vocab}  commands={train_ds.command_vocab}")

    model, _ = train_autovla(cfg, train_ds, device=args.device)
    metrics = evaluate_autovla(model, val_ds, device=args.device)
    print(f"REAL nuPlan val:  ADE={metrics['ade']:.3f} m  FDE={metrics['fde']:.3f} m  "
          f"(n={int(metrics['n'])})")


if __name__ == "__main__":
    main()
