"""SFT -> closed-loop RL fine-tuning, with before/after closed-loop metrics.

    python scripts/train_rl.py --device cpu --sft-epochs 12 --rl-iters 80
"""

from __future__ import annotations

import argparse

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data import SyntheticDrivingDataset
from driving_e2e_vla.evaluation import closed_loop_eval
from driving_e2e_vla.training import train_sft
from driving_e2e_vla.training.rl import train_rl


def _fmt(m: dict) -> str:
    return (f"return={m['cl_mean_return']:.3f}  collision={m['cl_collision_rate']:.2%}  "
            f"cmd-follow={m['cl_command_following']:.2%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--sft-epochs", type=int, default=12)
    ap.add_argument("--rl-iters", type=int, default=80)
    args = ap.parse_args()

    cfg = VLAConfig(head_type="action_token", epochs=args.sft_epochs, rl_iters=args.rl_iters)
    train_set = SyntheticDrivingDataset(cfg, size=2048, seed=cfg.seed)
    val_set = SyntheticDrivingDataset(cfg, size=512, seed=cfg.seed + 1)

    model, _ = train_sft(cfg, dataset=train_set, device=args.device, verbose=False)
    before = closed_loop_eval(model, val_set, cfg, device=args.device)
    print(f"SFT   : {_fmt(before)}")

    model, _ = train_rl(cfg, model, train_set, device=args.device, verbose=False)
    after = closed_loop_eval(model, val_set, cfg, device=args.device)
    print(f"SFT+RL: {_fmt(after)}")


if __name__ == "__main__":
    main()
