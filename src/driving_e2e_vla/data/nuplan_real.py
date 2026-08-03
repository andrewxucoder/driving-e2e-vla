"""Real nuPlan dataset loader (nuplan_v2 cache).

Loads the preprocessed real nuPlan scenarios — ego state, history, future
trajectory, a 4-way navigation command, and a natural-language instruction —
and exposes them in the form the AutoVLA model consumes: a context (ego /
history / instruction words / command) plus the ground-truth future trajectory.

The cache is produced from real nuPlan logs; this module does NOT synthesize
anything. The cache itself is not distributed with the package.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from driving_e2e_vla.config import AutoVLAConfig

DEFAULT_NUPLAN_DIR = Path(__file__).resolve().parents[3] / "data/nuplan"
_PAD, _UNK = 0, 1


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def build_instruction_vocab(instructions: list[str]) -> dict[str, int]:
    vocab: dict[str, int] = {"<pad>": _PAD, "<unk>": _UNK}
    for ins in instructions:
        for w in _words(ins):
            if w not in vocab:
                vocab[w] = len(vocab)
    return vocab


def _encode_instruction(text: str, vocab: dict[str, int], length: int) -> Tensor:
    ids = [vocab.get(w, _UNK) for w in _words(text)][:length]
    ids += [_PAD] * (length - len(ids))
    return torch.tensor(ids, dtype=torch.long)


class NuPlanRealDataset(Dataset):
    def __init__(
        self,
        cfg: AutoVLAConfig,
        split: str = "train",
        data_dir: str | Path = DEFAULT_NUPLAN_DIR,
        vocab: dict[str, int] | None = None,
        limit: int | None = None,
    ):
        self.cfg = cfg
        blob = torch.load(Path(data_dir) / f"{split}.pt", map_location="cpu", weights_only=False)
        samples = blob["samples"]
        if limit is not None:
            samples = samples[:limit]
        self.command_vocab: tuple = blob["command_vocab"]

        instructions = [s["instruction"] for s in samples]
        self.vocab = vocab if vocab is not None else build_instruction_vocab(instructions)

        self._items: list[dict[str, Tensor]] = []
        for s in samples:
            self._items.append(
                {
                    "ego_state": torch.as_tensor(np.asarray(s["ego_state"], np.float32)),
                    "history": torch.as_tensor(np.asarray(s["history"], np.float32)),
                    "instruction_ids": _encode_instruction(
                        s["instruction"], self.vocab, cfg.instr_len
                    ),
                    "command_id": int(s["command_id"]),
                    "future": torch.as_tensor(np.asarray(s["future"], np.float32)),
                }
            )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        return self._items[idx]


def collate_nuplan(batch: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {
        "ego_state": torch.stack([b["ego_state"] for b in batch]),
        "history": torch.stack([b["history"] for b in batch]),
        "instruction_ids": torch.stack([b["instruction_ids"] for b in batch]),
        "command_id": torch.tensor([b["command_id"] for b in batch], dtype=torch.long),
        "future": torch.stack([b["future"] for b in batch]),
    }
