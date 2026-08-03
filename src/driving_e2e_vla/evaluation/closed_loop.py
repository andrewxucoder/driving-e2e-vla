"""Reactive-rollout collision proxy.

A lightweight closed-loop-style check: execute the predicted trajectory while
neighbor agents advance at constant velocity, and report how often the executed
path comes within the collision radius, plus mean forward progress. Not a full
reactive simulator (that's the nuPlan/NAVSIM follow-on) — an honest proxy that
exercises the executed trajectory against moving agents.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data.sample import collate
from driving_e2e_vla.envs import ReactiveDrivingEnv
from driving_e2e_vla.models import DrivingVLA
from driving_e2e_vla.safety.guardian import min_clearance
from driving_e2e_vla.training.sft import move_batch, pick_device


@torch.no_grad()
def rollout_eval(
    model: DrivingVLA,
    dataset: Dataset,
    cfg: VLAConfig,
    device: str | None = None,
    n: int = 256,
) -> dict[str, float]:
    dev = pick_device(device)
    model = model.to(dev)
    model.eval()
    n = min(n, len(dataset))
    batch = collate([dataset[i] for i in range(n)])
    pred = model.predict(move_batch(batch, dev)).cpu()

    agents, mask = batch["agents"], batch["agents_mask"]
    collisions, progress = 0, 0.0
    for i in range(n):
        ego_xy = pred[i][:, :2]
        if min_clearance(ego_xy, agents[i], mask[i], cfg.dt) < cfg.collision_radius:
            collisions += 1
        progress += ego_xy[-1, 0].item()
    return {
        "reactive_collision_rate": collisions / n,
        "mean_progress_m": progress / n,
        "n": float(n),
    }


@torch.no_grad()
def closed_loop_eval(
    model: DrivingVLA,
    dataset: Dataset,
    cfg: VLAConfig,
    device: str | None = None,
    n: int = 256,
) -> dict[str, float]:
    """Greedy multi-step closed-loop rollout (re-plan each step) in the reactive env."""
    dev = pick_device(device)
    model = model.to(dev)
    model.eval()
    n = min(n, len(dataset))
    batch = move_batch(collate([dataset[i] for i in range(n)]), dev)

    env = ReactiveDrivingEnv(cfg)
    obs = env.reset(batch)
    total_r = torch.zeros(n, device=dev)
    any_collision = torch.zeros(n, device=dev)
    align_sum = torch.zeros(n, device=dev)
    steps = 0
    done = False
    while not done:
        reward, done, info = env.step(model.predict(obs))
        total_r += reward
        any_collision = torch.maximum(any_collision, info["collision"])
        align_sum += info["cmd_align"]
        steps += 1
        obs = env._obs()
    return {
        "cl_mean_return": total_r.mean().item(),
        "cl_collision_rate": any_collision.mean().item(),
        "cl_command_following": (align_sum / steps).mean().item(),
        "n": float(n),
    }
