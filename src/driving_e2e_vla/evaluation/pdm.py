"""Offline NAVSIM-style PDM proxy for planned trajectories.

This module replays cached logged-agent trajectories while scoring one predicted
4-second ego plan.  It is **not** a reactive closed-loop simulator and the result
is **not** official NAVSIM PDMS.  The lightweight proxy is:

  PDM-proxy = NC * (5*EP + 5*TTC + 2*Comf) / 12

NC (no collision), TTC (no imminent collision), EP (ego progress), and Comf
(comfort) are approximated locally.  Official DAC/DDC drivable-area terms are
omitted because the cache has no map raster, and collision uses an inflated
ego-heading-aligned box rather than the official evaluator geometry.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from driving_e2e_vla.data.navsim_real import collate_navsim
from driving_e2e_vla.models.autovla import AutoVLA
from driving_e2e_vla.training.sft import move_batch, pick_device

EGO_L, EGO_W = 4.6, 2.0      # ego footprint (m)
TTC_MARGIN = 2.5             # forward inflation for the imminent-collision gate (m)
A_MAX, J_MAX = 4.0, 8.0      # comfort bounds (m/s^2, m/s^3)
DT = 0.5


def _headings(traj: Tensor) -> Tensor:
    prev = torch.cat([torch.zeros_like(traj[:, :1]), traj[:, :-1]], dim=1)
    d = traj - prev
    return torch.atan2(d[..., 1], d[..., 0].clamp_min(1e-3))      # [B, H]


def _hits(traj, th, agents, mask, ego_l) -> Tensor:
    """Per-step collision flag [B, H] with inflated oriented-box overlap."""
    r = agents[..., :2] - traj.unsqueeze(2)                       # [B,H,A,2]
    c, s = torch.cos(th).unsqueeze(-1), torch.sin(th).unsqueeze(-1)
    rx = r[..., 0] * c + r[..., 1] * s
    ry = -r[..., 0] * s + r[..., 1] * c
    al, aw = agents[..., 2], agents[..., 3]
    hit = (rx.abs() < (ego_l + al) / 2) & (ry.abs() < (EGO_W + aw) / 2)
    return (hit & (mask > 0)).any(dim=2)                          # [B, H]


def pdm_score(pred: Tensor, gt: Tensor, agents: Tensor, mask: Tensor) -> dict[str, Tensor]:
    th = _headings(pred)
    nc = 1.0 - _hits(pred, th, agents, mask, EGO_L).any(dim=1).float()
    ttc = 1.0 - _hits(pred, th, agents, mask, EGO_L + TTC_MARGIN).any(dim=1).float()

    ep = (pred[:, -1, 0] / gt[:, -1, 0].clamp_min(0.5)).clamp(0.0, 1.0)

    accel = (pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]) / (DT * DT)
    jerk = (pred[:, 3:] - 3 * pred[:, 2:-1] + 3 * pred[:, 1:-2] - pred[:, :-3]) / (DT**3)
    comf = ((accel.norm(dim=-1).amax(1) < A_MAX) & (jerk.norm(dim=-1).amax(1) < J_MAX)).float()

    pdm_proxy = nc * (5 * ep + 5 * ttc + 2 * comf) / 12
    return {"pdm_proxy": pdm_proxy, "nc": nc, "ttc": ttc, "ep": ep, "comf": comf}


@torch.no_grad()
def evaluate_pdm(
    model: AutoVLA, dataset: Dataset, device: str | None = None, batch_size: int = 256
) -> dict[str, float]:
    dev = pick_device(device)
    model = model.to(dev).eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_navsim)
    agg: dict[str, list[Tensor]] = {}
    for batch in loader:
        batch = move_batch(batch, dev)
        pred = model.predict(batch)
        sc = pdm_score(pred, batch["future"], batch["agents"], batch["agent_mask"])
        for k, v in sc.items():
            agg.setdefault(k, []).append(v.cpu())
    out = {k: torch.cat(v).mean().item() for k, v in agg.items()}
    out["n"] = float(len(dataset))
    return out
