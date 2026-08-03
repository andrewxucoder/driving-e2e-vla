"""End-to-end demo on synthetic data: train -> eval -> safety -> reactive rollout.

Runs the whole pipeline in well under a minute on CPU/MPS, with zero external
data. Showcases the three action heads side-by-side under one backbone.

    python scripts/demo.py            # all three heads, short training
    python scripts/demo.py --epochs 3 --head flow
"""

from __future__ import annotations

import argparse

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data import SyntheticDrivingDataset
from driving_e2e_vla.evaluation import evaluate, rollout_eval
from driving_e2e_vla.policy import DrivingPolicy
from driving_e2e_vla.training import train_sft


def run_head(head: str, epochs: int, device: str | None) -> dict:
    cfg = VLAConfig(head_type=head, epochs=epochs)
    train_set = SyntheticDrivingDataset(cfg, size=2048, seed=cfg.seed)
    val_set = SyntheticDrivingDataset(cfg, size=512, seed=cfg.seed + 1)

    model, history = train_sft(cfg, dataset=train_set, device=device, verbose=False)
    metrics = evaluate(model, val_set, device=device)
    rollout = rollout_eval(model, val_set, cfg, device=device, n=256)

    # safety guardian over the same 256 val samples used by the rollout proxy
    from driving_e2e_vla.data.sample import collate

    batch = collate([val_set[i] for i in range(256)])
    _, reports = DrivingPolicy(model, cfg).act(batch)
    fallback_rate = sum(r.fallback for r in reports) / len(reports)

    return {
        "loss0": history[0],
        "lossN": history[-1],
        **metrics,
        **rollout,
        "guardian_fallback_rate": fallback_rate,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="all", choices=["all", "regression", "flow", "action_token"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    heads = ["regression", "flow", "action_token"] if args.head == "all" else [args.head]
    print(f"{'head':13s} {'loss0':>7s} {'lossN':>7s} {'ADE':>6s} {'FDE':>6s} "
          f"{'cmd-follow':>10s} {'collide':>8s} {'progress':>9s} {'fallback':>9s}")
    for head in heads:
        r = run_head(head, args.epochs, args.device)
        print(f"{head:13s} {r['loss0']:7.3f} {r['lossN']:7.3f} {r['ade']:6.2f} {r['fde']:6.2f} "
              f"{r['command_following_rate']:10.2%} {r['reactive_collision_rate']:8.2%} "
              f"{r['mean_progress_m']:9.1f} {r['guardian_fallback_rate']:9.2%}")


if __name__ == "__main__":
    main()
