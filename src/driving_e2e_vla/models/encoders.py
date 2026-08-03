"""Context encoder: turn a batched observation dict into a token sequence.

Early-fusion: ego, short history, route hint, nav command, and neighbor agents
are each projected to ``d_model`` and concatenated into one sequence that the
backbone attends over. The agent padding mask is propagated so padded neighbor
slots are ignored by attention.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from driving_e2e_vla.config import VLAConfig

# number of always-valid (non-agent) context tokens: ego, history, route, nav
NUM_FIXED_TOKENS = 4


class ContextEncoder(nn.Module):
    def __init__(self, cfg: VLAConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.ego_proj = nn.Linear(cfg.state_dim, d)
        self.hist_proj = nn.Linear(cfg.state_dim, d)
        self.route_proj = nn.Linear(cfg.route_intent_dim, d)
        self.nav_embed = nn.Embedding(cfg.num_nav_commands, d)
        self.agent_proj = nn.Linear(cfg.agent_dim, d)
        self.type_embed = nn.Parameter(torch.randn(NUM_FIXED_TOKENS + 1, d) * 0.02)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Return (tokens [B, T, d], key_padding_mask [B, T] with True = ignore)."""
        ego = self.ego_proj(batch["ego_state"])                      # [B, d]
        hist = self.hist_proj(batch["history"].mean(dim=1))          # [B, d]
        route = self.route_proj(batch["route_intent"])               # [B, d]
        nav = self.nav_embed(batch["nav_command"])                   # [B, d]
        agents = self.agent_proj(batch["agents"])                    # [B, N, d]

        # add a learned type embedding per token category
        ego = ego + self.type_embed[0]
        hist = hist + self.type_embed[1]
        route = route + self.type_embed[2]
        nav = nav + self.type_embed[3]
        agents = agents + self.type_embed[4]

        fixed = torch.stack([ego, hist, route, nav], dim=1)          # [B, 4, d]
        tokens = torch.cat([fixed, agents], dim=1)                   # [B, 4+N, d]

        b = tokens.shape[0]
        fixed_pad = torch.zeros(b, NUM_FIXED_TOKENS, dtype=torch.bool, device=tokens.device)
        agent_pad = ~batch["agents_mask"]                            # True = padded/ignore
        key_padding_mask = torch.cat([fixed_pad, agent_pad], dim=1)  # [B, 4+N]
        return tokens, key_padding_mask
