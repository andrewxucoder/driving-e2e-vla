import torch

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.models.autovla import AutoVLA

WORDS = 12


def _fake_batch(cfg: AutoVLAConfig, b: int = 8, vision: bool = False) -> dict:
    g = torch.Generator().manual_seed(0)
    dx = torch.rand(b, cfg.horizon, 1, generator=g) * 1.5
    dy = (torch.rand(b, cfg.horizon, 1, generator=g) - 0.5) * 1.0
    batch = {
        "ego_state": torch.randn(b, cfg.state_dim, generator=g),
        "history": torch.randn(b, cfg.hist_len, cfg.hist_dim, generator=g),
        "instruction_ids": torch.randint(0, WORDS, (b, cfg.instr_len), generator=g),
        "command_id": torch.randint(0, cfg.num_commands, (b,), generator=g),
        "future": torch.cumsum(torch.cat([dx, dy], dim=-1), dim=1),
    }
    if vision:
        batch["vis_feat"] = torch.randn(b, cfg.vis_dim, generator=g)
    return batch


def test_vision_adds_memory_token():
    cfg = AutoVLAConfig(horizon=8, use_vision=True, vis_dim=32, num_layers=2)
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    mem = model.context(_fake_batch(cfg, vision=True))
    assert mem.shape[1] == 5  # ego, hist, instr, cmd, vision


def test_no_vision_default_unchanged():
    cfg = AutoVLAConfig(horizon=8)  # use_vision False
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    mem = model.context(_fake_batch(cfg))
    assert mem.shape[1] == 4
    assert not hasattr(model, "vis_proj")


def test_vision_forward_and_predict():
    cfg = AutoVLAConfig(horizon=8, use_vision=True, vis_dim=32, num_layers=2)
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    batch = _fake_batch(cfg, vision=True)
    loss = model.compute_loss(batch)
    assert loss.requires_grad and torch.isfinite(loss)
    pred = model.predict(batch)
    assert pred.shape == (8, cfg.horizon, cfg.traj_dim)
