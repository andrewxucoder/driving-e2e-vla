"""Closed-loop RL fine-tuning of the action-token policy (REINFORCE).

Starting from the SFT policy, roll out short episodes in the reactive env,
score them with the closed-loop reward (safety + comfort + progress +
command-following), and update with policy gradient. A KL anchor to the frozen
SFT policy and an entropy bonus keep it from reward-hacking / collapsing.

Only the discrete ``action_token`` head exposes a proper stochastic policy with
log-probs, so RL fine-tuning runs on that head.
"""

from __future__ import annotations

import copy

import torch
from torch.distributions import Categorical, kl_divergence
from torch.utils.data import Dataset

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data.sample import collate
from driving_e2e_vla.envs import ReactiveDrivingEnv
from driving_e2e_vla.models import DrivingVLA
from driving_e2e_vla.models.heads.action_token import ActionTokenHead
from driving_e2e_vla.training.sft import move_batch, pick_device


def _sample_batch(dataset: Dataset, size: int, generator: torch.Generator) -> dict:
    idx = torch.randint(len(dataset), (size,), generator=generator).tolist()
    return collate([dataset[i] for i in idx])


def train_rl(
    cfg: VLAConfig,
    sft_model: DrivingVLA,
    dataset: Dataset,
    device: str | None = None,
    iters: int | None = None,
    batch_size: int = 64,
    verbose: bool = True,
) -> tuple[DrivingVLA, list[float]]:
    if not isinstance(sft_model.head, ActionTokenHead):
        raise ValueError("closed-loop RL fine-tuning requires head_type='action_token'")
    dev = pick_device(device)
    model = sft_model.to(dev)
    model.train()
    anchor = copy.deepcopy(sft_model).to(dev).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.rl_lr)
    env = ReactiveDrivingEnv(cfg)
    gen = torch.Generator().manual_seed(cfg.seed)
    iters = iters or cfg.rl_iters

    history: list[float] = []
    for it in range(iters):
        batch = move_batch(_sample_batch(dataset, batch_size, gen), dev)
        obs = env.reset(batch)

        logps, ents, kls, rewards = [], [], [], []
        done = False
        while not done:
            cond = model.cond(obs)
            dist = Categorical(logits=model.head._logits(cond))
            idx = dist.sample()
            logps.append(dist.log_prob(idx).sum(dim=(1, 2)))
            ents.append(dist.entropy().sum(dim=(1, 2)))
            with torch.no_grad():
                a_dist = Categorical(logits=anchor.head._logits(anchor.cond(obs)))
            kls.append(kl_divergence(dist, a_dist).sum(dim=(1, 2)))

            traj = model.head.detokenize(idx)
            reward, done, _ = env.step(traj)
            rewards.append(reward)
            obs = env._obs()

        ep_return = torch.stack(rewards).sum(dim=0)              # [B]
        adv = (ep_return - ep_return.mean()) / (ep_return.std() + 1e-6)
        logp_sum = torch.stack(logps).sum(dim=0)                 # [B]
        loss = (
            -(adv.detach() * logp_sum).mean()
            - cfg.rl_entropy_coef * torch.stack(ents).mean()
            + cfg.rl_kl_coef * torch.stack(kls).mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        history.append(ep_return.mean().item())
        if verbose and (it + 1) % 10 == 0:
            print(f"iter {it + 1:3d}/{iters}  mean_return={history[-1]:.3f}")
    return model, history
