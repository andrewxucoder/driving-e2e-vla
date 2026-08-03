"""Synthetic command-conditioned driving dataset.

The future trajectory is *generated from* the nav command + ego speed, so a model
genuinely learns the command -> trajectory-shape mapping (and the command-following
metric is meaningful). This lets the whole pipeline run end-to-end with zero
external data; real nuPlan/NAVSIM samples drop in through the same contract.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data.sample import DrivingSample
from driving_e2e_vla.tokenizers.nav_command import NavCommand

_LANE_WIDTH = 3.5
_TURN_YAW_RATE = 0.18  # rad per step for TURN_*


def _smoothstep(u: np.ndarray) -> np.ndarray:
    return 3 * u**2 - 2 * u**3


def _build_traj(cmd: int, speed: float, cfg: VLAConfig, rng: np.random.Generator) -> np.ndarray:
    """Return [horizon, 3] (x, y, psi) in ego frame (x forward, y left)."""
    H, dt = cfg.horizon, cfg.dt
    t = np.arange(1, H + 1)
    fwd = speed * dt

    if cmd in (NavCommand.TURN_LEFT, NavCommand.TURN_RIGHT):
        sign = 1.0 if cmd == NavCommand.TURN_LEFT else -1.0
        psi = sign * _TURN_YAW_RATE * t
        dx = fwd * np.cos(psi)
        dy = fwd * np.sin(psi)
        x = np.cumsum(dx)
        y = np.cumsum(dy)
    elif cmd in (NavCommand.LANE_CHANGE_LEFT, NavCommand.LANE_CHANGE_RIGHT, NavCommand.TAKE_EXIT):
        sign = 1.0 if cmd == NavCommand.LANE_CHANGE_LEFT else -1.0
        decel = 0.75 if cmd == NavCommand.TAKE_EXIT else 1.0
        x = fwd * decel * t
        y = sign * _LANE_WIDTH * _smoothstep(t / H)
        psi = np.gradient(y, x + 1e-6)
        psi = np.clip(psi, -0.5, 0.5)
    elif cmd == NavCommand.DECELERATE:
        ramp = np.linspace(1.0, 0.3, H)
        x = np.cumsum(fwd * ramp)
        y = np.zeros(H)
        psi = np.zeros(H)
    else:  # FOLLOW_LANE
        x = fwd * t
        y = np.zeros(H)
        psi = np.zeros(H)

    traj = np.stack([x, y, psi], axis=-1).astype(np.float32)
    traj += rng.normal(0, 0.05, traj.shape).astype(np.float32)
    return traj


def _make_sample(cfg: VLAConfig, rng: np.random.Generator) -> DrivingSample:
    cmd = int(rng.integers(0, cfg.num_nav_commands))
    speed = float(rng.uniform(3.0, 15.0))

    traj = _build_traj(cmd, speed, cfg, rng)

    yaw_rate = 0.0
    if cmd == NavCommand.TURN_LEFT:
        yaw_rate = _TURN_YAW_RATE
    elif cmd == NavCommand.TURN_RIGHT:
        yaw_rate = -_TURN_YAW_RATE
    accel = -1.5 if cmd in (NavCommand.DECELERATE, NavCommand.TAKE_EXIT) else 0.0
    ego = np.array([speed, 0.0, accel, yaw_rate, speed], dtype=np.float32)
    ego += rng.normal(0, 0.02, ego.shape).astype(np.float32)

    history = np.tile(ego, (cfg.hist_len, 1)).astype(np.float32)
    history += rng.normal(0, 0.05, history.shape).astype(np.float32)

    n_valid = int(rng.integers(0, cfg.num_agents + 1))
    agents = np.zeros((cfg.num_agents, cfg.agent_dim), dtype=np.float32)
    mask = np.zeros(cfg.num_agents, dtype=bool)
    for i in range(n_valid):
        dx = rng.uniform(2.0, 40.0)
        dy = rng.uniform(-7.0, 7.0)
        dvx = rng.uniform(-3.0, 3.0)
        dvy = rng.uniform(-1.0, 1.0)
        h = rng.uniform(-np.pi, np.pi)
        agents[i] = [dx, dy, dvx, dvy, np.sin(h), np.cos(h)]
        mask[i] = True

    sign = float(np.sign(_lateral_target(cmd)))
    theta = sign * rng.uniform(0.1, 0.5)
    route_intent = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)

    return DrivingSample(
        ego_state=torch.from_numpy(ego),
        history=torch.from_numpy(history),
        agents=torch.from_numpy(agents),
        agents_mask=torch.from_numpy(mask),
        nav_command=cmd,
        route_intent=torch.from_numpy(route_intent),
        future_traj=torch.from_numpy(traj),
    )


def _lateral_target(cmd: int) -> float:
    from driving_e2e_vla.tokenizers.nav_command import expected_lateral_sign

    return float(expected_lateral_sign(cmd))


class SyntheticDrivingDataset(Dataset):
    """Deterministic (seeded) synthetic dataset of command-conditioned samples."""

    def __init__(self, cfg: VLAConfig, size: int = 2048, seed: int | None = None):
        self.cfg = cfg
        self.size = size
        base_seed = cfg.seed if seed is None else seed
        rng = np.random.default_rng(base_seed)
        self._samples = [_make_sample(cfg, rng) for _ in range(size)]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> DrivingSample:
        return self._samples[idx]
