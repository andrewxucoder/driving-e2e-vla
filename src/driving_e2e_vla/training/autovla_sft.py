"""Next-token SFT for the AutoVLA model on real nuPlan trajectories."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.data import DataLoader, Dataset

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.nuplan_real import collate_nuplan
from driving_e2e_vla.models.autovla import AutoVLA
from driving_e2e_vla.training.sft import move_batch, pick_device


def train_autovla(
    cfg: AutoVLAConfig,
    train_ds: Dataset,
    device: str | None = None,
    verbose: bool = True,
    collate_fn: Callable = collate_nuplan,
    word_vocab_size: int | None = None,
) -> tuple[AutoVLA, list[float]]:
    torch.manual_seed(cfg.seed)
    dev = pick_device(device)
    loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn
    )
    vocab_size = word_vocab_size if word_vocab_size is not None else len(train_ds.vocab)
    model = AutoVLA(cfg, word_vocab_size=vocab_size).to(dev)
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
            bs = batch["command_id"].shape[0]
            total += loss.item() * bs
            n += bs
        history.append(total / max(1, n))
        if verbose:
            print(f"epoch {epoch + 1:2d}/{cfg.epochs}  ce_loss={history[-1]:.4f}")
    return model, history
