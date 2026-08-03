import torch

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.models.autovla import ActionTokenizer, AutoVLA

WORDS = 24


def _fake_batch(cfg: AutoVLAConfig, b: int = 8) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    # in-range per-step deltas -> cumulative trajectory
    dx = torch.rand(b, cfg.horizon, 1, generator=g) * 1.5
    dy = (torch.rand(b, cfg.horizon, 1, generator=g) - 0.5) * 1.0
    future = torch.cumsum(torch.cat([dx, dy], dim=-1), dim=1)
    return {
        "ego_state": torch.randn(b, cfg.state_dim, generator=g),
        "history": torch.randn(b, cfg.hist_len, cfg.hist_dim, generator=g),
        "instruction_ids": torch.randint(0, WORDS, (b, cfg.instr_len), generator=g),
        "command_id": torch.randint(0, cfg.num_commands, (b,), generator=g),
        "future": future,
    }


def test_action_tokenizer_roundtrip_within_bin():
    cfg = AutoVLAConfig()
    tk = ActionTokenizer(cfg)
    fut = _fake_batch(cfg, b=16)["future"]
    recon = tk.detokenize(tk.tokenize(fut))
    # cumulative error is bounded by per-step quantization accumulated; check per-step delta
    d_true = fut[:, 0]
    d_rec = recon[:, 0]
    bin_x = (cfg.dx_range[1] - cfg.dx_range[0]) / cfg.vx
    bin_y = (cfg.dy_range[1] - cfg.dy_range[0]) / cfg.vy
    assert (d_true[:, 0] - d_rec[:, 0]).abs().max() <= bin_x
    assert (d_true[:, 1] - d_rec[:, 1]).abs().max() <= bin_y


def test_forward_loss_and_autoregressive_predict():
    cfg = AutoVLAConfig(num_layers=2)
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    batch = _fake_batch(cfg)
    loss = model.compute_loss(batch)
    assert loss.requires_grad and torch.isfinite(loss)
    pred = model.predict(batch)
    assert pred.shape == (8, cfg.horizon, cfg.traj_dim)


def test_overfits_single_batch():
    cfg = AutoVLAConfig(num_layers=2)
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    batch = _fake_batch(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    l0 = model.compute_loss(batch).item()
    for _ in range(60):
        opt.zero_grad()
        loss = model.compute_loss(batch)
        loss.backward()
        opt.step()
    assert model.compute_loss(batch).item() < l0 * 0.7
