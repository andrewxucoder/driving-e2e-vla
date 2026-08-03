"""Open-loop metrics: ADE / FDE and command-following rate.

Command-following replaces the (out-of-scope) super-horizon route metrics: it
checks the predicted trajectory's net lateral direction matches the high-level
nav command (turn/lane-change left vs right vs straight).
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from driving_e2e_vla.data.sample import collate
from driving_e2e_vla.models import DrivingVLA
from driving_e2e_vla.tokenizers.nav_command import expected_lateral_sign
from driving_e2e_vla.training.sft import move_batch, pick_device

_STRAIGHT_TOL = 1.5   # m: |lateral| below this counts as "straight"
_LATERAL_MIN = 0.8    # m: lateral commands must move at least this far


def ade_fde(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    d = torch.norm(pred[..., :2] - gt[..., :2], dim=-1)   # [B, H]
    return d.mean().item(), d[:, -1].mean().item()


def command_following_rate(pred: torch.Tensor, nav_commands: torch.Tensor) -> float:
    y_final = pred[:, -1, 1]
    correct = 0
    cmds = nav_commands.tolist()
    for i, c in enumerate(cmds):
        s = expected_lateral_sign(c)
        y = y_final[i].item()
        ok = abs(y) < _STRAIGHT_TOL if s == 0 else (y * s > 0 and abs(y) > _LATERAL_MIN)
        correct += int(ok)
    return correct / max(1, len(cmds))


@torch.no_grad()
def evaluate(
    model: DrivingVLA, dataset: Dataset, device: str | None = None, batch_size: int = 128
) -> dict[str, float]:
    dev = pick_device(device)
    model = model.to(dev)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)
    preds, gts, navs = [], [], []
    for batch in loader:
        b = move_batch(batch, dev)
        preds.append(model.predict(b).cpu())
        gts.append(batch["future_traj"])
        navs.append(batch["nav_command"])
    pred, gt, nav = torch.cat(preds), torch.cat(gts), torch.cat(navs)
    ade, fde = ade_fde(pred, gt)
    return {
        "ade": ade,
        "fde": fde,
        "command_following_rate": command_following_rate(pred, nav),
        "n": float(pred.shape[0]),
    }
