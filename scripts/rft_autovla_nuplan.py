"""SFT -> GRPO RFT on the SAME real AutoVLA model (real nuPlan).

Closes the #3 gap: imitation SFT and reinforcement RFT now run on one model
(not a separate synthetic head). Reports open-loop ADE/FDE/jerk before and after
GRPO, so the RFT effect (group-relative advantage on -ADE/-jerk, KL-anchored) is
visible on the real model.

    python scripts/rft_autovla_nuplan.py --device mps --epochs 4 --rft-iters 60
"""

from __future__ import annotations

import argparse

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.nuplan_real import DEFAULT_NUPLAN_DIR, NuPlanRealDataset
from driving_e2e_vla.evaluation.autovla_eval import evaluate_autovla
from driving_e2e_vla.training.autovla_grpo import train_grpo
from driving_e2e_vla.training.autovla_sft import train_autovla


def _show(tag: str, m: dict) -> None:
    print(f"  {tag:14s}  ADE={m['ade']:.3f}  FDE={m['fde']:.3f}  jerk={m['jerk']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--rft-iters", type=int, default=60)
    ap.add_argument("--train-size", type=int, default=None)
    ap.add_argument("--val-size", type=int, default=None)
    ap.add_argument("--data-dir", default=str(DEFAULT_NUPLAN_DIR))
    args = ap.parse_args()

    cfg = AutoVLAConfig(epochs=args.epochs, rft_iters=args.rft_iters)
    train_ds = NuPlanRealDataset(cfg, "train", args.data_dir, limit=args.train_size)
    val_ds = NuPlanRealDataset(cfg, "val", args.data_dir, vocab=train_ds.vocab, limit=args.val_size)
    print(f"REAL nuPlan  train={len(train_ds)}  val={len(val_ds)}\n")

    print("[1/2] SFT (imitation)")
    model, _ = train_autovla(cfg, train_ds, device=args.device, verbose=False)
    sft = evaluate_autovla(model, val_ds, device=args.device)
    _show("after SFT", sft)

    print(f"\n[2/2] GRPO RFT on the same model ({cfg.rft_group} samples/scene, "
          f"KL anchor={cfg.rft_kl_coef})")
    model, _ = train_grpo(cfg, model, train_ds, device=args.device)
    rft = evaluate_autovla(model, val_ds, device=args.device)
    _show("after RFT", rft)

    dade = (sft["ade"] - rft["ade"]) / sft["ade"] * 100
    djerk = (sft["jerk"] - rft["jerk"]) / sft["jerk"] * 100
    print(f"\nRFT effect:  ADE {dade:+.1f}%   jerk {djerk:+.1f}%  (same model, SFT->GRPO)")


if __name__ == "__main__":
    main()
