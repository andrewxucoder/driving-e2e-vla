"""Deterministic safety guardian.

The VLA never has final authority: every predicted trajectory is checked against
collision / off-road / speed limits by deterministic code, and replaced by a
conservative braking fallback on violation. This is the "VLA 不掌握最终安全裁决权"
boundary made concrete.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from driving_e2e_vla.config import VLAConfig


def _agent_positions(agents: Tensor, mask: Tensor, horizon: int, dt: float) -> Tensor:
    """Constant-velocity rollout of valid agents -> [n_valid, horizon, 2]."""
    valid = agents[mask]                          # [n, 6]: dx,dy,dvx,dvy,sin,cos
    if valid.numel() == 0:
        return valid.new_zeros((0, horizon, 2))
    steps = torch.arange(1, horizon + 1, device=agents.device, dtype=valid.dtype)
    pos0 = valid[:, None, :2]                     # [n,1,2]
    vel = valid[:, None, 2:4]                     # [n,1,2]
    return pos0 + vel * (steps[None, :, None] * dt)


def min_clearance(ego_xy: Tensor, agents: Tensor, mask: Tensor, dt: float) -> float:
    """Minimum ego-agent distance over the horizon; +inf if no valid agents."""
    horizon = ego_xy.shape[0]
    agent_traj = _agent_positions(agents, mask, horizon, dt)
    if agent_traj.shape[0] == 0:
        return float("inf")
    d = torch.norm(agent_traj - ego_xy[None], dim=-1)   # [n, H]
    return d.min().item()


def _brake_fallback(traj: Tensor) -> Tensor:
    """Conservative forward-only decaying-speed trajectory in ego frame."""
    h = traj.shape[0]
    v0 = torch.norm(traj[0, :2]).clamp(max=8.0)
    out = torch.zeros_like(traj)
    x = torch.zeros((), device=traj.device, dtype=traj.dtype)
    for t in range(h):
        x = x + v0 * (0.6 ** t)
        out[t, 0] = x
    return out


@dataclass
class SafetyReport:
    collision: bool
    off_road: bool
    overspeed: bool
    fallback: bool


class SafetyGuardian:
    def __init__(self, cfg: VLAConfig):
        self.cfg = cfg

    def check_sample(
        self, traj: Tensor, agents: Tensor, mask: Tensor
    ) -> tuple[Tensor, SafetyReport]:
        cfg = self.cfg
        ego_xy = traj[:, :2]
        collision = min_clearance(ego_xy, agents, mask, cfg.dt) < cfg.collision_radius
        off_road = bool((ego_xy[:, 1].abs() > cfg.max_abs_lateral).any())
        step_disp = torch.norm(ego_xy[1:] - ego_xy[:-1], dim=-1)
        overspeed = bool((step_disp > cfg.max_step_speed).any())
        violated = collision or off_road or overspeed
        safe = _brake_fallback(traj) if violated else traj
        return safe, SafetyReport(collision, off_road, overspeed, violated)

    def check_batch(
        self, traj: Tensor, agents: Tensor, mask: Tensor
    ) -> tuple[Tensor, list[SafetyReport]]:
        out = torch.empty_like(traj)
        reports: list[SafetyReport] = []
        for i in range(traj.shape[0]):
            safe, rep = self.check_sample(traj[i], agents[i], mask[i])
            out[i] = safe
            reports.append(rep)
        return out, reports
