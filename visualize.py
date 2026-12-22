import argparse
import json
import os
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets import IMAGENET_MEAN, IMAGENET_STD, load_sequence_list
from evaluate import load_trainable_checkpoint
from models import build_rgsf_net


def _norm_heatmap(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.clip(np.round((arr - mn) / (mx - mn) * 255.0), 0, 255).astype(np.uint8)


def _overlay_heatmap(rgb: np.ndarray, heat_2d: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    h, w = rgb.shape[:2]
    hm = cv2.resize(_norm_heatmap(heat_2d), (w, h), interpolation=cv2.INTER_LINEAR)
    cm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    cm_rgb = cv2.cvtColor(cm, cv2.COLOR_BGR2RGB)
    return np.clip((1.0 - alpha) * rgb.astype(np.float32) + alpha * cm_rgb.astype(np.float32), 0, 255).astype(np.uint8)


@torch.no_grad()
def generate_mechanism_figure(
    ckpt_path: str,
    dataset_name: str,
    seq_name: str,
    start_idx: int,
    out_path: str,
    clip_len: int = 5,
    frame_pick: int = 2,
    data_root: Optional[str] = None,
    weights_root: Optional[str] = None,
):
    """Generates internal interpretability heatmaps (Input, GT, Raw Diff, MRGA Gate, WHBD Uncertainty, WHBD HF, Pred)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    img_size = cfg.get("img_size", 512)
    model = build_rgsf_net(
        backbone=cfg.get("backbone", "sam2.1_l"),
        weights_root=weights_root,
        adapter_type=cfg.get("adapter_type", "msta"),
        adapter_rank=cfg.get("adapter_rank", 48),
        motion_type=cfg.get("motion_type", "mrga_v2"),
        decoder_type=cfg.get("decoder_type", "whbd_idwt"),
        mid_channels=cfg.get("mid_channels", 96),
    )
    load_trainable_checkpoint(model, ckpt_path, device="cuda")

    seqs = dict(load_sequence_list(dataset_name, "test", use_cache_512=False, data_root=data_root))
    frames = seqs[seq_name]
    start_idx = max(0, min(start_idx, max(0, len(frames) - clip_len)))
    sub = frames[start_idx : start_idx + clip_len]
    while len(sub) < clip_len:
        sub.append(sub[-1])

    rgbs, gts, tensors = [], [], []
    for ip, gp, _ in sub:
        bgr = cv2.imread(ip, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
        rgbs.append(rgb)
        gts.append(gt)
        rs = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        norm = ((rs / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
        tensors.append(torch.from_numpy(norm).permute(2, 0, 1))

    clip = torch.stack(tensors, dim=0).unsqueeze(0).cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        preds, aux = model(clip, return_aux=True)
    prob = torch.sigmoid(preds[0][0, frame_pick, 0].float()).cpu().numpy()

    rgb_c = rgbs[frame_pick]
    gt_c = gts[frame_pick]
    h0, w0 = rgb_c.shape[:2]
    pred_u8 = np.clip(np.round(cv2.resize(prob, (w0, h0)) * 255.0), 0, 255).astype(np.uint8)

    raw_diff = aux["mrga1"]["raw_diff"][0, frame_pick, 0].float().cpu().numpy()
    g_spat = aux["mrga1"]["g_spat"][0, frame_pick, 0].float().cpu().numpy()
    u_map = aux["whbd1"]["uncertainty"][frame_pick, 0].float().cpu().numpy()
    hf_map = aux["whbd1"]["hf_energy"][frame_pick, 0].float().cpu().numpy()

    panels = [
        ("Input Frame", rgb_c, None),
        ("Ground Truth", gt_c, "gray"),
        ("Raw 1st-Order Diff", _overlay_heatmap(rgb_c, raw_diff), None),
        ("MRGA Gate", _overlay_heatmap(rgb_c, g_spat), None),
        ("WHBD Uncertainty", _overlay_heatmap(rgb_c, u_map), None),
        ("WHBD Enhanced HF", _overlay_heatmap(rgb_c, hf_map), None),
        ("RGSF-Net++ Pred", pred_u8, "gray"),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.1), dpi=300)
    for ax, (title, im, cmap) in zip(axes, panels):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved mechanism figure -> {out_path}")


def generate_sequence_comparison(
    dataset_name: str,
    seq_name: str,
    method_dirs: dict,
    out_path: str,
    n_frames: int = 5,
    data_root: Optional[str] = None,
):
    """Generates multi-frame qualitative comparison grid across methods."""
    seqs = dict(load_sequence_list(dataset_name, "test", use_cache_512=False, data_root=data_root))
    frames = seqs[seq_name]
    idxs = np.linspace(0, len(frames) - 1, min(n_frames, len(frames)), dtype=int)

    rows = ["Input", "GT"] + list(method_dirs.keys())
    fig, axes = plt.subplots(len(rows), len(idxs), figsize=(2.8 * len(idxs), 2.1 * len(rows)), dpi=300)
    if len(rows) == 1:
        axes = axes[None, :]

    for col, fi in enumerate(idxs):
        ip, gp, mname = frames[fi]
        rgb = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"Frame #{fi+1}", fontsize=9)
        axes[1, col].imshow(gt, cmap="gray")
        for r_idx, (_, p_root) in enumerate(method_dirs.items(), start=2):
            pp = os.path.join(p_root, seq_name, mname)
            pm = cv2.imread(pp, cv2.IMREAD_GRAYSCALE)
            if pm is None:
                pm = np.zeros_like(gt)
            axes[r_idx, col].imshow(pm, cmap="gray")

    for r_idx, label in enumerate(rows):
        axes[r_idx, 0].set_ylabel(label, fontsize=10, fontweight="bold", rotation=90, labelpad=6)
        for col in range(len(idxs)):
            axes[r_idx, col].set_xticks([])
            axes[r_idx, col].set_yticks([])

    plt.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sequence comparison -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="camotion")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--weights_root", type=str, default=None)
    parser.add_argument("--seq", type=str, required=True)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    generate_mechanism_figure(
        args.ckpt,
        args.dataset,
        args.seq,
        args.start_idx,
        args.out,
        data_root=args.data_root,
        weights_root=args.weights_root,
    )
