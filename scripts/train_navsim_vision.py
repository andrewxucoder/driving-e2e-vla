"""Train the vision-conditioned AutoVLA on REAL NAVSIM, with a vision ablation.

Closes the #1 gap vs the AutoVLA recipe: a real camera stream. Same autoregressive
action-token model as the nuPlan path, plus a frozen DINOv2 CAM_F0 token. Trains
twice on identical data/seed — with and without the vision token — and reports
open-loop ADE/FDE for both, isolating what the perception features buy.

    python scripts/build_navsim_cache.py --data-root /path/to/navsim/dataset \
      --model /path/to/dinov2-base --out-dir data/navsim --per-log 60 --device mps
    python scripts/train_navsim_vision.py --device mps --epochs 12
"""

from __future__ import annotations

import argparse

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.navsim_real import (
    DEFAULT_NAVSIM_DIR,
    NavsimRealDataset,
    collate_navsim,
)
from driving_e2e_vla.evaluation.autovla_eval import evaluate_autovla
from driving_e2e_vla.training.autovla_sft import train_autovla


def _make_cfg(train_ds: NavsimRealDataset, epochs: int, use_vision: bool) -> AutoVLAConfig:
    return AutoVLAConfig(
        horizon=8,
        num_commands=4,
        instr_len=16,
        vx=32,
        vy=20,
        dx_range=train_ds.dx_range,
        dy_range=train_ds.dy_range,
        use_vision=use_vision,
        vis_dim=train_ds.vis_dim,
        epochs=epochs,
        batch_size=128,
    )


def _run(train_ds, val_ds, epochs, device, use_vision):
    cfg = _make_cfg(train_ds, epochs, use_vision)
    model, hist = train_autovla(
        cfg, train_ds, device=device, collate_fn=collate_navsim,
        word_vocab_size=len(train_ds.vocab), verbose=False,
    )
    metrics = evaluate_autovla(model, val_ds, device=device, collate_fn=collate_navsim)
    return hist[0], hist[-1], metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--data-dir", default=str(DEFAULT_NAVSIM_DIR))
    args = ap.parse_args()

    cfg0 = AutoVLAConfig(horizon=8, num_commands=4, instr_len=16)
    train_ds = NavsimRealDataset(cfg0, "train", args.data_dir)
    val_ds = NavsimRealDataset(cfg0, "val", args.data_dir, vocab=train_ds.vocab)
    print(f"REAL NAVSIM  train={len(train_ds)}  val={len(val_ds)}  "
          f"vis_dim={train_ds.vis_dim}  commands={train_ds.command_vocab}")
    print(f"per-step delta ranges  dx={tuple(round(x,2) for x in train_ds.dx_range)}  "
          f"dy={tuple(round(x,2) for x in train_ds.dy_range)}\n")

    print("ablation: training with and without the DINOv2 vision token "
          "(identical data/seed)\n")
    rows = []
    for use_vision in (False, True):
        l0, lf, m = _run(train_ds, val_ds, args.epochs, args.device, use_vision)
        tag = "state+cmd (+vision)" if use_vision else "state+cmd (no vision)"
        rows.append((tag, l0, lf, m))
        print(f"  {tag:24s}  CE {l0:.3f}->{lf:.3f}  "
              f"ADE={m['ade']:.3f}  FDE={m['fde']:.3f}  (n={int(m['n'])})")

    base, vis = rows[0][3], rows[1][3]
    dade = (base["ade"] - vis["ade"]) / base["ade"] * 100
    print(f"\nvision token: ADE {base['ade']:.3f} -> {vis['ade']:.3f}  "
          f"({dade:+.1f}%)   FDE {base['fde']:.3f} -> {vis['fde']:.3f}")


if __name__ == "__main__":
    main()
