"""Real NAVSIM dataset loader (vision-conditioned AutoVLA path).

Loads the cache built by ``scripts/build_navsim_cache.py`` from real NAVSIM
(OpenScene) logs: ego state, history, future trajectory, a 4-way driving
command, a templated instruction, and a frozen **DINOv2 CAM_F0 feature**. This
is the visual stream AutoVLA conditions on — the field the nuPlan cache lacks.

Same contract / collate shape as ``nuplan_real`` plus ``vis_feat``; the model
only attends to ``vis_feat`` when ``cfg.use_vision`` is set, so the with/without
-vision ablation is a clean toggle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.nuplan_real import build_instruction_vocab, _encode_instruction

DEFAULT_NAVSIM_DIR = Path(__file__).resolve().parents[3] / "data/navsim"


class NavsimRealDataset(Dataset):
    def __init__(
        self,
        cfg: AutoVLAConfig,
        split: str = "train",
        data_dir: str | Path = DEFAULT_NAVSIM_DIR,
        vocab: dict[str, int] | None = None,
        limit: int | None = None,
        with_agents: bool = False,
    ):
        self.cfg = cfg
        self.with_agents = with_agents
        blob = torch.load(Path(data_dir) / f"{split}.pt", map_location="cpu", weights_only=False)
        samples = blob["samples"]
        if limit is not None:
            samples = samples[:limit]
        self.command_vocab: tuple = blob["command_vocab"]
        self.dx_range: tuple[float, float] = blob["dx_range"]
        self.dy_range: tuple[float, float] = blob["dy_range"]
        self.vis_dim: int = blob["vis_dim"]

        instructions = [s["instruction"] for s in samples]
        self.vocab = vocab if vocab is not None else build_instruction_vocab(instructions)

        self._items: list[dict[str, Tensor]] = []
        for s in samples:
            item = {
                "ego_state": torch.as_tensor(np.asarray(s["ego_state"], np.float32)),
                "history": torch.as_tensor(np.asarray(s["history"], np.float32)),
                "instruction_ids": _encode_instruction(
                    s["instruction"], self.vocab, cfg.instr_len
                ),
                "command_id": int(s["command_id"]),
                "future": torch.as_tensor(np.asarray(s["future"], np.float32)),
                "vis_feat": torch.as_tensor(np.asarray(s["vis_feat"], np.float32)),
            }
            if with_agents:
                item["agents"] = torch.as_tensor(np.asarray(s["agents"], np.float32))
                item["agent_mask"] = torch.as_tensor(np.asarray(s["agent_mask"], np.float32))
            self._items.append(item)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        return self._items[idx]


def collate_navsim(batch: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    out = {
        "ego_state": torch.stack([b["ego_state"] for b in batch]),
        "history": torch.stack([b["history"] for b in batch]),
        "instruction_ids": torch.stack([b["instruction_ids"] for b in batch]),
        "command_id": torch.tensor([b["command_id"] for b in batch], dtype=torch.long),
        "future": torch.stack([b["future"] for b in batch]),
        "vis_feat": torch.stack([b["vis_feat"] for b in batch]),
    }
    if "agents" in batch[0]:
        out["agents"] = torch.stack([b["agents"] for b in batch])
        out["agent_mask"] = torch.stack([b["agent_mask"] for b in batch])
    return out
