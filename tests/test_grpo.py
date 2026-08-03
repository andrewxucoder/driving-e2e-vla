import torch
from torch.utils.data import Dataset

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.nuplan_real import collate_nuplan
from driving_e2e_vla.models.autovla import AutoVLA
from driving_e2e_vla.training.autovla_grpo import train_grpo

WORDS = 12


class _ToyDriving(Dataset):
    """Tiny dataset: future is a noisy forward drift so reward has signal."""

    def __init__(self, cfg: AutoVLAConfig, n: int = 32):
        g = torch.Generator().manual_seed(1)
        self.items = []
        for _ in range(n):
            dx = torch.rand(cfg.horizon, 1, generator=g) * 1.2 + 0.3
            dy = (torch.rand(cfg.horizon, 1, generator=g) - 0.5) * 0.4
            self.items.append({
                "ego_state": torch.randn(cfg.state_dim, generator=g),
                "history": torch.randn(cfg.hist_len, cfg.hist_dim, generator=g),
                "instruction_ids": torch.randint(0, WORDS, (cfg.instr_len,), generator=g),
                "command_id": int(torch.randint(0, cfg.num_commands, (1,), generator=g)),
                "future": torch.cumsum(torch.cat([dx, dy], dim=-1), dim=0),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def test_grpo_runs_and_updates():
    cfg = AutoVLAConfig(horizon=8, num_layers=2, rft_iters=5, rft_group=4,
                        rft_batch_scenes=8)
    ds = _ToyDriving(cfg)
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    before = [p.detach().clone() for p in model.parameters()]
    model, hist = train_grpo(cfg, model, ds, device="cpu",
                             collate_fn=collate_nuplan, verbose=False)
    assert len(hist) == 5
    assert all(torch.isfinite(torch.tensor(h["reward"])) for h in hist)
    assert all(h["kl"] >= 0 for h in hist)  # k3 estimator is non-negative
    after = list(model.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


def test_sample_and_logprob_shapes():
    cfg = AutoVLAConfig(horizon=8, num_layers=2)
    model = AutoVLA(cfg, word_vocab_size=WORDS)
    ds = _ToyDriving(cfg, n=6)
    batch = collate_nuplan([ds[i] for i in range(6)])
    tokens = model.sample_actions(batch, temperature=1.0)
    assert tokens.shape == (6, cfg.horizon)
    lp = model.action_logprob(batch, tokens)
    assert lp.shape == (6,) and lp.requires_grad
