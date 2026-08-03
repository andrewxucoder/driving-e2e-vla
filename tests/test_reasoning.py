import torch

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.models.autovla import AutoVLA, ManeuverTokenizer

WORDS = 12


def _cfg(**kw) -> AutoVLAConfig:
    return AutoVLAConfig(horizon=8, use_reasoning=True, reason_steps=4, num_layers=2, **kw)


def _fake_batch(cfg: AutoVLAConfig, b: int = 8) -> dict:
    g = torch.Generator().manual_seed(0)
    dx = torch.rand(b, cfg.horizon, 1, generator=g) * 1.5
    dy = (torch.rand(b, cfg.horizon, 1, generator=g) - 0.5) * 1.0
    return {
        "ego_state": torch.randn(b, cfg.state_dim, generator=g),
        "history": torch.randn(b, cfg.hist_len, cfg.hist_dim, generator=g),
        "instruction_ids": torch.randint(0, WORDS, (b, cfg.instr_len), generator=g),
        "command_id": torch.randint(0, cfg.num_commands, (b,), generator=g),
        "future": torch.cumsum(torch.cat([dx, dy], dim=-1), dim=1),
    }


def test_maneuver_tokenizer_labels():
    cfg = _cfg()
    tok = ManeuverTokenizer(cfg)
    # forward-left turn: steady fwd, positive lateral
    fwd = torch.ones(1, cfg.horizon, 1)
    lat = torch.full((1, cfg.horizon, 1), 0.3)
    traj = torch.cumsum(torch.cat([fwd, lat], dim=-1), dim=1)
    man = tok.derive(traj)
    assert man.shape == (1, cfg.reason_steps)
    assert (man >= 0).all() and (man < cfg.maneuver_vocab).all()
    # all-left -> lateral class 0 -> maneuver % reason_lat == 0
    assert (man % cfg.reason_lat == 0).all()
    # braking to a stop -> final segment longitudinal class "stop" (3)
    stop = torch.cat([torch.cumsum(torch.ones(1, 4, 2) * 0.6, dim=1),
                      torch.cumsum(torch.ones(1, 4, 2) * 0.6, dim=1)[:, -1:].repeat(1, 4, 1)], dim=1)
    assert tok.derive(stop)[0, -1] // cfg.reason_lat == 3


def test_reasoning_forward_predict():
    cfg = _cfg()
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    assert model.context(_fake_batch(cfg)).shape[1] == 4  # context unchanged
    loss = model.compute_loss(_fake_batch(cfg))
    assert loss.requires_grad and torch.isfinite(loss)
    pred = model.predict(_fake_batch(cfg))
    assert pred.shape == (8, cfg.horizon, cfg.traj_dim)
    assert model.last_maneuvers.shape == (8, cfg.reason_steps)


def test_reasoning_off_is_default_path():
    cfg = AutoVLAConfig(horizon=8)
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    assert model.r == 0 and not hasattr(model, "reason_head")
    assert model.pos_embed.shape[0] == cfg.horizon
