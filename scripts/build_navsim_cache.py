"""Build a real-NAVSIM cache for the vision-conditioned AutoVLA path.

NAVSIM (OpenScene) logs give *real* multi-view cameras + ego pose + a 4-way
``driving_command`` + the human future trajectory. This script turns them into
the same kind of cache the nuPlan path uses, plus one extra field: a frozen
CAM_F0 feature per sample — the visual stream AutoVLA conditions on. The
encoder can be DINOv2 (768-d CLS) or Qwen3-VL (2048-d pooled hidden state).

For each sampled frame we emit, in the *current ego frame*:
  ego_state(5)=[vx,vy,ax,ay,yaw_rate] · history(hist_len,2) · future(horizon,2)
  command_id(0..3 from driving_command) · vis_feat(768 or 2048) · instruction(text)

Split is by log so train/val never share a log. Output: ``{train,val}.pt`` with
``samples`` + ``command_vocab`` + recommended per-step delta ranges (percentiles).

    python scripts/build_navsim_cache.py \
      --data-root /path/to/navsim/dataset \
      --model /path/to/dinov2-base \
      --out-dir data/navsim --split mini --per-log 60 --device mps
"""

from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

OUT_DIRS = {
    "dinov2": Path(__file__).resolve().parents[1] / "data/navsim",
    "qwen3vl": Path(__file__).resolve().parents[1] / "data/navsim_qwen",
}
DT = 0.5
HIST_LEN = 10
HORIZON = 8
MAX_AGENTS = 32             # nearest collidable agents kept per future step
AGENT_RADIUS = 40.0         # m: ignore agents beyond this from ego
COLLIDABLE = ("vehicle", "pedestrian", "bicycle")
# NAVSIM driving_command one-hot order: [left, straight, right, unknown]
COMMAND_VOCAB = ("turn_left", "go_straight", "turn_right", "unknown")
COMMAND_TEXT = {
    0: "turn left at the intersection",
    1: "continue straight ahead",
    2: "turn right at the intersection",
    3: "follow the route",
}


def _quat_yaw(q: list[float]) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _ego_frame(points: np.ndarray, origin: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(-yaw), math.sin(-yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (points - origin) @ rot.T


def _agents_in_ego(frame: dict, origin: np.ndarray, yaw: float, fpos: np.ndarray,
                   fyaw: float) -> np.ndarray:
    """Collidable agent boxes of `frame` expressed in the reference ego frame.

    Boxes are stored in their own frame's ego coords; lift to world via that
    frame's pose (fpos, fyaw), then into the reference frame (origin, yaw).
    Returns [k, 5] = (x, y, length, width, heading).
    """
    a = frame["anns"]
    names, boxes = a["gt_names"], np.asarray(a["gt_boxes"], dtype=np.float64)
    keep = np.array([n in COLLIDABLE for n in names], dtype=bool)
    if not keep.any():
        return np.zeros((0, 5), dtype=np.float32)
    boxes = boxes[keep]
    c, s = math.cos(fyaw), math.sin(fyaw)
    world = boxes[:, :2] @ np.array([[c, -s], [s, c]]).T + fpos
    rc, rs = math.cos(-yaw), math.sin(-yaw)
    rel = (world - origin) @ np.array([[rc, -rs], [rs, rc]]).T
    head = boxes[:, 6] + fyaw - yaw
    out = np.column_stack([rel, boxes[:, 3], boxes[:, 4], head]).astype(np.float32)
    d = np.linalg.norm(rel, axis=1)
    out = out[d <= AGENT_RADIUS]
    if len(out) > MAX_AGENTS:
        out = out[np.argsort(np.linalg.norm(out[:, :2], axis=1))[:MAX_AGENTS]]
    return out


def _sample_records(log: list[dict], stride: int) -> list[dict]:
    """Cheap pass (no image decode): one record per valid frame."""
    pos = np.array([f["ego2global_translation"][:2] for f in log], dtype=np.float64)
    yaw = np.array([_quat_yaw(f["ego2global_rotation"]) for f in log], dtype=np.float64)
    out: list[dict] = []
    for i in range(HIST_LEN, len(log) - HORIZON, stride):
        o, h = pos[i], yaw[i]
        future = _ego_frame(pos[i + 1 : i + 1 + HORIZON], o, h)
        history = _ego_frame(pos[i - HIST_LEN : i], o, h)
        vel = _ego_frame(pos[i : i + 1], pos[i - 1], h)[0] / DT  # ego-frame vx,vy
        ax, ay = log[i]["ego_dynamic_state"][:2]
        yaw_rate = (yaw[i] - yaw[i - 1]) / DT
        ego_state = np.array([vel[0], vel[1], ax, ay, yaw_rate], dtype=np.float32)
        cmd = int(np.argmax(log[i]["driving_command"]))
        img_rel = log[i]["cams"]["CAM_F0"]["data_path"]
        # logged agents over the future horizon, in the current ego frame (non-reactive)
        agents = np.zeros((HORIZON, MAX_AGENTS, 5), dtype=np.float32)
        amask = np.zeros((HORIZON, MAX_AGENTS), dtype=np.float32)
        for t in range(HORIZON):
            fi = i + 1 + t
            ag = _agents_in_ego(log[fi], o, h, pos[fi], yaw[fi])
            if len(ag):
                agents[t, : len(ag)] = ag
                amask[t, : len(ag)] = 1.0
        out.append(
            {
                "ego_state": ego_state,
                "history": history.astype(np.float32),
                "future": future.astype(np.float32),
                "command_id": cmd,
                "instruction": COMMAND_TEXT[cmd],
                "agents": agents,
                "agent_mask": amask,
                "_img": img_rel,
            }
        )
    return out


@torch.no_grad()
def _encode_qwen3vl(
    records: list[dict], blob_dir: Path, device: str, model: str
) -> Tensor:
    """Fuse CAM_F0 + the navigation instruction through frozen Qwen3-VL-2B and
    mean-pool the last hidden state -> 2048-d token (a real VLM-as-encoder feature)."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(model)
    net = Qwen3VLForConditionalGeneration.from_pretrained(
        model, torch_dtype=torch.float16
    ).eval().to(device)

    feats: list[Tensor] = []
    for k, r in enumerate(records):
        img = Image.open(blob_dir / r["_img"]).convert("RGB").resize((256, 144))
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": f"Instruction: {r['instruction']}. "
                                     f"Describe the scene for trajectory planning."},
        ]}]
        inp = proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(device)
        h = net(**inp, output_hidden_states=True).hidden_states[-1]   # [1, seq, 2048]
        m = inp["attention_mask"].unsqueeze(-1).to(h.dtype)
        feats.append(((h * m).sum(1) / m.sum(1)).float().cpu())
        if (k + 1) % 256 == 0:
            print(f"  encoded {k + 1}/{len(records)} (qwen3vl)")
    return torch.cat(feats)


@torch.no_grad()
def _encode_images(
    records: list[dict], blob_dir: Path, device: str, model: str, batch: int = 32
) -> Tensor:
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(model)
    net = AutoModel.from_pretrained(model).eval().to(device)

    feats: list[Tensor] = []
    buf: list[Image.Image] = []

    def flush() -> None:
        if not buf:
            return
        inp = proc(images=buf, return_tensors="pt").to(device)
        cls = net(**inp).last_hidden_state[:, 0]  # CLS token [b, 768]
        feats.append(cls.cpu())
        buf.clear()

    for k, r in enumerate(records):
        buf.append(Image.open(blob_dir / r["_img"]).convert("RGB"))
        if len(buf) == batch:
            flush()
        if (k + 1) % 256 == 0:
            print(f"  encoded {k + 1}/{len(records)} images")
    flush()
    return torch.cat(feats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mini")
    ap.add_argument("--per-log", type=int, default=60, help="max sampled frames per log")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--device", default="mps")
    ap.add_argument(
        "--data-root", type=Path, required=True,
        help="NAVSIM dataset root containing navsim_logs/ and sensor_blobs/",
    )
    ap.add_argument(
        "--model", required=True,
        help="local encoder directory or Hugging Face model id",
    )
    ap.add_argument(
        "--out-dir", type=Path, default=None,
        help="cache output directory (default: data/navsim[_qwen])",
    )
    ap.add_argument("--encoder", choices=["dinov2", "qwen3vl"], default="dinov2",
                    help="frozen visual encoder: DINOv2 CLS (768d) or Qwen3-VL hidden (2048d)")
    args = ap.parse_args()

    out_dir = args.out_dir or OUT_DIRS[args.encoder]
    encode = _encode_qwen3vl if args.encoder == "qwen3vl" else _encode_images
    log_dir = args.data_root / "navsim_logs" / args.split
    blob_dir = args.data_root / "sensor_blobs" / args.split
    logs = sorted(log_dir.glob("*.pkl"))
    print(f"{len(logs)} logs in {log_dir}  | encoder={args.encoder}")

    n_val = max(1, int(len(logs) * args.val_ratio))
    splits = {"val": logs[-n_val:], "train": logs[:-n_val]}

    for split, files in splits.items():
        records: list[dict] = []
        for fp in files:
            log = pickle.load(open(fp, "rb"))
            recs = _sample_records(log, stride=1)
            if len(recs) > args.per_log:
                idx = np.linspace(0, len(recs) - 1, args.per_log).round().astype(int)
                recs = [recs[j] for j in idx]
            records.extend(recs)
        print(f"[{split}] {len(records)} samples from {len(files)} logs; encoding...")
        vis = encode(records, blob_dir, args.device, args.model)

        samples = []
        for r, v in zip(records, vis):
            samples.append(
                {
                    "ego_state": r["ego_state"],
                    "history": r["history"],
                    "future": r["future"],
                    "command_id": r["command_id"],
                    "instruction": r["instruction"],
                    "agents": r["agents"],
                    "agent_mask": r["agent_mask"],
                    "vis_feat": v.clone(),
                }
            )

        fut = np.stack([s["future"] for s in samples])
        d = fut - np.concatenate([np.zeros_like(fut[:, :1]), fut[:, :-1]], axis=1)
        dx_rng = (float(np.percentile(d[..., 0], 0.5)), float(np.percentile(d[..., 0], 99.5)))
        dy_rng = (float(np.percentile(d[..., 1], 0.5)), float(np.percentile(d[..., 1], 99.5)))
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "samples": samples,
                "command_vocab": COMMAND_VOCAB,
                "dx_range": dx_rng,
                "dy_range": dy_rng,
                "vis_dim": int(vis.shape[1]),
                "horizon": HORIZON,
            },
            out_dir / f"{split}.pt",
        )
        cmds = np.bincount([s["command_id"] for s in samples], minlength=4)
        print(f"[{split}] saved {len(samples)}  dx{tuple(round(x,2) for x in dx_rng)} "
              f"dy{tuple(round(x,2) for x in dy_rng)}  cmd_counts={cmds.tolist()}")


if __name__ == "__main__":
    main()
