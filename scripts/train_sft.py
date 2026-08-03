"""Train a single VLA head via SFT and save the checkpoint.

    python scripts/train_sft.py --head flow --epochs 10 --out outputs/flow.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.evaluation import evaluate
from driving_e2e_vla.training import train_sft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="regression",
                    choices=["regression", "flow", "action_token"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="outputs/model.pt")
    args = ap.parse_args()

    cfg = VLAConfig(head_type=args.head, epochs=args.epochs)
    model, history = train_sft(cfg, device=args.device)

    from driving_e2e_vla.data import SyntheticDrivingDataset

    val = SyntheticDrivingDataset(cfg, size=512, seed=cfg.seed + 1)
    print("val:", evaluate(model, val, device=args.device))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg.__dict__}, out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
