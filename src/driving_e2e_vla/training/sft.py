"""Supervised fine-tuning (imitation) loop.

Trains the VLA to imitate the (synthetic or real) expert future trajectory
conditioned on observation + nav command. This is the prototype's main training
stage; closed-loop RL fine-tuning is a documented follow-on (see README).
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data.sample import collate
from driving_e2e_vla.data.synthetic import SyntheticDrivingDataset
from driving_e2e_vla.models import DrivingVLA


def pick_device(override: str | None = None) -> torch.device:
    if override:
        return torch.device(override)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def train_sft(
    cfg: VLAConfig,
    dataset: Dataset | None = None,
    device: str | None = None,
    verbose: bool = True,
) -> tuple[DrivingVLA, list[float]]:
    torch.manual_seed(cfg.seed)
    dev = pick_device(device)
    if dataset is None:
        dataset = SyntheticDrivingDataset(cfg, size=2048)

    loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate
    )
    model = DrivingVLA(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history: list[float] = []
    for epoch in range(cfg.epochs):
        model.train()
        total, n = 0.0, 0
        for batch in loader:
            batch = move_batch(batch, dev)
            loss = model.compute_loss(batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * batch["nav_command"].shape[0]
            n += batch["nav_command"].shape[0]
        avg = total / max(1, n)
        history.append(avg)
        if verbose:
            print(f"epoch {epoch + 1:2d}/{cfg.epochs}  loss={avg:.4f}")
    return model, history
