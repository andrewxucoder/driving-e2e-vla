"""AutoVLA-style autoregressive driving model (real-nuPlan version).

Faithful to the AutoVLA recipe (Zhou et al., NeurIPS 2025): a single
autoregressive model that, conditioned on observation + a natural-language
navigation instruction, generates a discrete **action-token** sequence which
detokenizes to the future trajectory. Trained by next-token SFT.

Adapted to the preprocessed real nuPlan cache (state + language + trajectory;
no camera tensors in this cache, so the visual stream is omitted here).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from driving_e2e_vla.config import AutoVLAConfig


class ActionTokenizer(nn.Module):
    """Tokenize per-step (dx, dy) deltas into a single token on a 2D grid."""

    def __init__(self, cfg: AutoVLAConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("dx_lo", torch.tensor(cfg.dx_range[0]))
        self.register_buffer("dx_hi", torch.tensor(cfg.dx_range[1]))
        self.register_buffer("dy_lo", torch.tensor(cfg.dy_range[0]))
        self.register_buffer("dy_hi", torch.tensor(cfg.dy_range[1]))

    def _deltas(self, traj: Tensor) -> Tensor:
        prev = torch.cat([torch.zeros_like(traj[:, :1]), traj[:, :-1]], dim=1)
        return traj - prev

    def tokenize(self, traj: Tensor) -> Tensor:
        d = self._deltas(traj)
        cfg = self.cfg
        bx = torch.floor((d[..., 0] - self.dx_lo) / (self.dx_hi - self.dx_lo) * cfg.vx)
        by = torch.floor((d[..., 1] - self.dy_lo) / (self.dy_hi - self.dy_lo) * cfg.vy)
        bx = bx.clamp(0, cfg.vx - 1).long()
        by = by.clamp(0, cfg.vy - 1).long()
        return bx * cfg.vy + by

    def detokenize(self, tokens: Tensor) -> Tensor:
        cfg = self.cfg
        bx = (tokens // cfg.vy).float()
        by = (tokens % cfg.vy).float()
        dx = self.dx_lo + (bx + 0.5) / cfg.vx * (self.dx_hi - self.dx_lo)
        dy = self.dy_lo + (by + 0.5) / cfg.vy * (self.dy_hi - self.dy_lo)
        return torch.cumsum(torch.stack([dx, dy], dim=-1), dim=1)


class ManeuverTokenizer:
    """Derive a coarse maneuver plan (the slow-thinking CoT) from a trajectory.

    Splits the horizon into ``reason_steps`` segments and labels each with a
    longitudinal class (decel/keep/accel/stop) x lateral class (left/straight/
    right). Deterministic and templated — but it gives the model an explicit
    intermediate plan to emit *before* the action tokens, as AutoVLA does.
    """

    STOP_DX = 0.15      # per-step forward < this (~0.3 m/s) => stopped
    ACC = 1.15          # segment speed / current speed ratios
    DEC = 0.85
    LAT = 0.4           # net lateral displacement (m) for a turn/lane-change

    def __init__(self, cfg: AutoVLAConfig):
        self.cfg = cfg

    def derive(self, traj: Tensor) -> Tensor:
        cfg = self.cfg
        prev = torch.cat([torch.zeros_like(traj[:, :1]), traj[:, :-1]], dim=1)
        d = traj - prev                                   # per-step (dx, dy)
        v0 = d[:, 0, 0].clamp(min=0.1)                    # current fwd speed proxy
        segs = torch.chunk(torch.arange(traj.shape[1]), cfg.reason_steps)
        out = []
        for idx in segs:
            dx = d[:, idx, 0].mean(dim=1)
            dy = d[:, idx, 1].sum(dim=1)
            ratio = dx / v0
            lon = torch.full_like(dx, 1.0)                # keep
            lon = torch.where(ratio > self.ACC, torch.full_like(dx, 2.0), lon)  # accel
            lon = torch.where(ratio < self.DEC, torch.full_like(dx, 0.0), lon)  # decel
            lon = torch.where(dx < self.STOP_DX, torch.full_like(dx, 3.0), lon)  # stop
            lat = torch.full_like(dy, 1.0)                # straight
            lat = torch.where(dy > self.LAT, torch.full_like(dy, 0.0), lat)     # left
            lat = torch.where(dy < -self.LAT, torch.full_like(dy, 2.0), lat)    # right
            out.append((lon.long() * cfg.reason_lat + lat.long()))
        return torch.stack(out, dim=1)                    # [B, reason_steps]


class AutoVLA(nn.Module):
    def __init__(self, cfg: AutoVLAConfig, word_vocab_size: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        # context encoders -> 4 memory tokens
        self.ego_proj = nn.Linear(cfg.state_dim, d)
        self.hist_proj = nn.Linear(cfg.hist_len * cfg.hist_dim, d)
        self.word_embed = nn.Embedding(word_vocab_size, d, padding_idx=0)
        self.cmd_embed = nn.Embedding(cfg.num_commands, d)
        # optional visual stream: frozen DINOv2 feature -> one memory token.
        # LayerNorm + heavy dropout: the raw scene feature otherwise memorizes the
        # handful of NAVSIM mini logs (lower train CE, worse val ADE).
        if cfg.use_vision:
            self.vis_proj = nn.Sequential(
                nn.LayerNorm(cfg.vis_dim),
                nn.Dropout(cfg.vis_dropout),
                nn.Linear(cfg.vis_dim, cfg.vis_bottleneck),
                nn.GELU(),
                nn.Linear(cfg.vis_bottleneck, d),
            )
        # autoregressive action decoder
        self.tok = ActionTokenizer(cfg)
        self.action_embed = nn.Embedding(cfg.vocab, d)
        self.bos = nn.Parameter(torch.randn(d) * 0.02)
        # optional slow-thinking: emit R maneuver tokens before the H action tokens,
        # one shared autoregressive stream (AutoVLA reasoning-then-action).
        self.r = cfg.reason_steps if cfg.use_reasoning else 0
        self.pos_embed = nn.Parameter(torch.randn(self.r + cfg.horizon, d) * 0.02)
        if cfg.use_reasoning:
            self.maneuver_tok = ManeuverTokenizer(cfg)
            self.reason_embed = nn.Embedding(cfg.maneuver_vocab, d)
            self.reason_head = nn.Linear(d, cfg.maneuver_vocab)
        layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=4 * d,
            dropout=cfg.dropout, batch_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.num_layers)
        self.head = nn.Linear(d, cfg.vocab)

    def context(self, batch: dict[str, Tensor]) -> Tensor:
        ego = self.ego_proj(batch["ego_state"])
        hist = self.hist_proj(batch["history"].flatten(1))
        ids = batch["instruction_ids"]
        mask = (ids != 0).float().unsqueeze(-1)
        instr = (self.word_embed(ids) * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        cmd = self.cmd_embed(batch["command_id"])
        tokens = [ego, hist, instr, cmd]
        if self.cfg.use_vision and "vis_feat" in batch:
            tokens.append(self.vis_proj(batch["vis_feat"]))
        return torch.stack(tokens, dim=1)  # [B, 4(+1), d]

    def _causal(self, n: int, device: torch.device) -> Tensor:
        return torch.triu(torch.full((n, n), float("-inf"), device=device), diagonal=1)

    def _logits(self, memory: Tensor, tgt_tokens: Tensor) -> Tensor:
        # teacher forcing: input = [BOS, a_1 .. a_{H-1}], predict a_1 .. a_H
        b, h = tgt_tokens.shape
        prev = self.action_embed(tgt_tokens[:, :-1])                 # [B, H-1, d]
        bos = self.bos.expand(b, 1, -1)
        seq = torch.cat([bos, prev], dim=1) + self.pos_embed[:h]     # [B, H, d]
        out = self.decoder(seq, memory, tgt_mask=self._causal(h, seq.device))
        return self.head(out)                                        # [B, H, vocab]

    def _logits_reasoning(
        self, memory: Tensor, reason_tok: Tensor, action_tok: Tensor
    ) -> tuple[Tensor, Tensor]:
        # one stream: [BOS, r_1..r_R, a_1..a_{H-1}] -> predict r_1..r_R, a_1..a_H
        b = action_tok.shape[0]
        r, h = self.r, action_tok.shape[1]
        bos = self.bos.expand(b, 1, -1)
        seq = torch.cat(
            [bos, self.reason_embed(reason_tok), self.action_embed(action_tok[:, :-1])],
            dim=1,
        ) + self.pos_embed[: r + h]
        out = self.decoder(seq, memory, tgt_mask=self._causal(r + h, seq.device))
        return self.reason_head(out[:, :r]), self.head(out[:, r:])

    def compute_loss(self, batch: dict[str, Tensor]) -> Tensor:
        memory = self.context(batch)
        tokens = self.tok.tokenize(batch["future"])
        if not self.cfg.use_reasoning:
            logits = self._logits(memory, tokens)
            return F.cross_entropy(logits.reshape(-1, self.cfg.vocab), tokens.reshape(-1))
        reason = self.maneuver_tok.derive(batch["future"])
        r_logits, a_logits = self._logits_reasoning(memory, reason, tokens)
        a_loss = F.cross_entropy(a_logits.reshape(-1, self.cfg.vocab), tokens.reshape(-1))
        r_loss = F.cross_entropy(
            r_logits.reshape(-1, self.cfg.maneuver_vocab), reason.reshape(-1)
        )
        return a_loss + self.cfg.reason_loss_weight * r_loss

    @torch.no_grad()
    def _reason_prefix(self, memory: Tensor) -> list[Tensor]:
        """Greedily roll out the maneuver plan; return [bos, r_emb...] for decoding."""
        emb = [self.bos.expand(memory.shape[0], -1)]
        maneuvers: list[Tensor] = []
        for _ in range(self.r):
            seq = torch.stack(emb, dim=1) + self.pos_embed[: len(emb)]
            out = self.decoder(seq, memory, tgt_mask=self._causal(len(emb), seq.device))
            m = self.reason_head(out[:, -1]).argmax(dim=-1)
            maneuvers.append(m)
            emb.append(self.reason_embed(m))
        if maneuvers:
            self.last_maneuvers = torch.stack(maneuvers, dim=1)      # [B, R]
        return emb

    @torch.no_grad()
    def predict(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        memory = self.context(batch)
        emb = self._reason_prefix(memory) if self.cfg.use_reasoning else [
            self.bos.expand(memory.shape[0], -1)
        ]
        tokens: list[Tensor] = []
        for _ in range(self.cfg.horizon):
            seq = torch.stack(emb, dim=1) + self.pos_embed[: len(emb)]
            out = self.decoder(seq, memory, tgt_mask=self._causal(len(emb), seq.device))
            tok = self.head(out[:, -1]).argmax(dim=-1)               # [B]
            tokens.append(tok)
            emb.append(self.action_embed(tok))
        return self.tok.detokenize(torch.stack(tokens, dim=1))       # [B, H, 2]

    @torch.no_grad()
    def sample_actions(self, batch: dict[str, Tensor], temperature: float = 1.0) -> Tensor:
        """Sample one action-token trajectory per row (for GRPO rollouts)."""
        self.eval()
        memory = self.context(batch)
        emb = self._reason_prefix(memory) if self.cfg.use_reasoning else [
            self.bos.expand(memory.shape[0], -1)
        ]
        tokens: list[Tensor] = []
        for _ in range(self.cfg.horizon):
            seq = torch.stack(emb, dim=1) + self.pos_embed[: len(emb)]
            out = self.decoder(seq, memory, tgt_mask=self._causal(len(emb), seq.device))
            probs = torch.softmax(self.head(out[:, -1]) / temperature, dim=-1)
            tok = torch.multinomial(probs, 1).squeeze(-1)            # [B]
            tokens.append(tok)
            emb.append(self.action_embed(tok))
        return torch.stack(tokens, dim=1)                            # [B, H]

    def action_logprob(self, batch: dict[str, Tensor], action_tokens: Tensor) -> Tensor:
        """Sequence log-prob of given action tokens (grad-enabled; for GRPO/KL)."""
        memory = self.context(batch)
        if self.cfg.use_reasoning:
            reason = self.maneuver_tok.derive(batch["future"]) if "future" in batch else None
            reason = reason if reason is not None else self.last_maneuvers
            _, a_logits = self._logits_reasoning(memory, reason, action_tokens)
        else:
            a_logits = self._logits(memory, action_tokens)
        logp = torch.log_softmax(a_logits, dim=-1)
        return logp.gather(-1, action_tokens.unsqueeze(-1)).squeeze(-1).sum(dim=1)  # [B]
