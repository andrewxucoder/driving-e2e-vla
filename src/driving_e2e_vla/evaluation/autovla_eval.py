"""Open-loop ADE / FDE evaluation for AutoVLA on real nuPlan val."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.data import DataLoader, Dataset

from driving_e2e_vla.data.nuplan_real import collate_nuplan
from driving_e2e_vla.evaluation.metrics import ade_fde
from driving_e2e_vla.models.autovla import AutoVLA
from driving_e2e_vla.training.sft import move_batch, pick_device


@torch.no_grad()
def evaluate_autovla(
    model: AutoVLA,
    dataset: Dataset,
    device: str | None = None,
    batch_size: int = 256,
    collate_fn: Callable = collate_nuplan,
) -> dict[str, float]:
    dev = pick_device(device)
    model = model.to(dev)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)
    preds, gts = [], []
    for batch in loader:
        preds.append(model.predict(move_batch(batch, dev)).cpu())
        gts.append(batch["future"])
    pred, gt = torch.cat(preds), torch.cat(gts)
    ade, fde = ade_fde(pred, gt)
    jerk = (pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]).norm(dim=-1).mean().item()
    return {"ade": ade, "fde": fde, "jerk": jerk, "n": float(pred.shape[0])}
