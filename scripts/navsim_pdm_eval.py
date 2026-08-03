"""Offline NAVSIM-style PDM proxy: SFT vs GRPO RFT on the AutoVLA model.

This is logged-trajectory replay, not reactive simulation and not official
NAVSIM PDMS. It scores a fixed 4-second plan against cached logged agents and
aggregates approximate no-collision / TTC / ego-progress / comfort terms.

    python scripts/build_navsim_cache.py --data-root /path/to/navsim/dataset \
      --model /path/to/dinov2-base --out-dir data/navsim --per-log 250 --device mps
    python scripts/navsim_pdm_eval.py --device mps --epochs 10 --rft-iters 60
"""

from __future__ import annotations

import argparse

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.navsim_real import DEFAULT_NAVSIM_DIR, NavsimRealDataset, collate_navsim
from driving_e2e_vla.evaluation.autovla_eval import evaluate_autovla
from driving_e2e_vla.evaluation.pdm import evaluate_pdm
from driving_e2e_vla.training.autovla_grpo import train_grpo
from driving_e2e_vla.training.autovla_sft import train_autovla


def _show(tag, ol, pdm):
    print(f"  {tag:11s} | open-loop ADE={ol['ade']:.3f} FDE={ol['fde']:.3f} | "
          f"PDM-proxy={pdm['pdm_proxy']:.3f}  NC={pdm['nc']:.3f} TTC={pdm['ttc']:.3f} "
          f"EP={pdm['ep']:.3f} Comf={pdm['comf']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--rft-iters", type=int, default=60)
    ap.add_argument("--data-dir", default=str(DEFAULT_NAVSIM_DIR))
    args = ap.parse_args()

    cfg0 = AutoVLAConfig(horizon=8, num_commands=4, instr_len=16)
    train_ds = NavsimRealDataset(cfg0, "train", args.data_dir, with_agents=True)
    val_ds = NavsimRealDataset(cfg0, "val", args.data_dir, vocab=train_ds.vocab, with_agents=True)
    print(f"REAL NAVSIM  train={len(train_ds)}  val={len(val_ds)}  (with logged agents)\n")

    cfg = AutoVLAConfig(
        horizon=8, num_commands=4, instr_len=16, vx=32, vy=20,
        dx_range=train_ds.dx_range, dy_range=train_ds.dy_range,
        epochs=args.epochs, batch_size=128, rft_iters=args.rft_iters,
    )

    print("[1/2] SFT (imitation)")
    model, _ = train_autovla(cfg, train_ds, device=args.device, collate_fn=collate_navsim,
                             word_vocab_size=len(train_ds.vocab), verbose=False)
    ol = evaluate_autovla(model, val_ds, device=args.device, collate_fn=collate_navsim)
    pdm = evaluate_pdm(model, val_ds, device=args.device)
    _show("after SFT", ol, pdm)

    print(f"\n[2/2] GRPO RFT (safety+comfort+progress reward, {cfg.rft_group} samples/scene)")
    model, _ = train_grpo(cfg, model, train_ds, device=args.device,
                          collate_fn=collate_navsim, verbose=False)
    ol2 = evaluate_autovla(model, val_ds, device=args.device, collate_fn=collate_navsim)
    pdm2 = evaluate_pdm(model, val_ds, device=args.device)
    _show("after RFT", ol2, pdm2)

    dp = ((pdm2["pdm_proxy"] - pdm["pdm_proxy"])
          / max(pdm["pdm_proxy"], 1e-6) * 100)
    print(f"\nRFT effect on offline PDM proxy:  {pdm['pdm_proxy']:.3f} "
          f"-> {pdm2['pdm_proxy']:.3f} ({dp:+.1f}%)")


if __name__ == "__main__":
    main()
