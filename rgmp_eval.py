"""Training-Free Reliability-Guided SAM2.1 Memory Propagation (RG-MP) for RGSF-Net++.

Reuses the exact same frozen SAM2.1-Hiera checkpoint loaded by RGSF-Net++
(zero extra parameters, zero external VLM or optical-flow models, zero manual prompts).
"""

import argparse
import json
import os
import shutil
import tempfile
import time

import cv2
import numpy as np
import torch

from datasets import load_cad_all_frames, load_sequence_list
from evaluate import _preprocess_frame, format_metrics_line, load_trainable_checkpoint
from metrics import _aggregate_records, _eval_single_sequence, evaluate_predictions
from models import build_rgsf_net
from models.rgsf_net import BACKBONE_SPECS, _ensure_sam2_path, resolve_backbone_ckpt


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return inter / max(union, 1.0)


def select_pivotal_frames(probs: np.ndarray, top_k: int = 3, thresh: float = 0.5):
    """Selects top-K well-spaced high-reliability anchor frames using WHBD uncertainty and temporal consensus."""
    n = probs.shape[0]
    masks = probs >= thresh
    scores = np.zeros(n, dtype=np.float32)

    for i in range(n):
        p = probs[i]
        m = masks[i]
        area = float(m.mean())
        if area < 0.0005 or area > 0.90:
            scores[i] = 0.0
            continue
        u = 4.0 * p * (1.0 - p)
        fg_cert = float((p[m] * (1.0 - u[m])).mean())
        active = p > 0.10
        edge_sharp = 1.0 - float(u[active].mean()) if active.any() else 0.0

        cons_vals = []
        if i > 0:
            cons_vals.append(_binary_iou(m, masks[i - 1]))
        if i + 1 < n:
            cons_vals.append(_binary_iou(m, masks[i + 1]))
        t_cons = float(np.mean(cons_vals)) if cons_vals else 1.0

        scores[i] = fg_cert * max(edge_sharp, 0.05) * (0.4 + 0.6 * t_cons)

    if scores.max() <= 0:
        return [n // 2], scores

    min_gap = max(1, n // max(top_k + 1, 2))
    selected = []
    order = np.argsort(-scores)
    best_score = float(scores[order[0]])
    for idx in order:
        if len(selected) >= top_k:
            break
        if len(selected) > 0 and float(scores[idx]) < 0.75 * best_score:
            break
        if all(abs(int(idx) - s) >= min_gap for s in selected):
            selected.append(int(idx))

    if not selected:
        selected = [int(order[0])]
    return sorted(selected), scores


@torch.no_grad()
def predict_rgsf_probs_for_frames(model, img_paths, img_size=512, clip_len=5, window_stride=2, batch_clips=4):
    n = len(img_paths)
    tensors = [_preprocess_frame(cv2.imread(ip, cv2.IMREAD_COLOR), img_size) for ip in img_paths]
    if clip_len == 1:
        windows = [[i] for i in range(n)]
    elif n <= clip_len:
        windows = [list(range(n)) + [n - 1] * (clip_len - n)]
    else:
        starts = list(range(0, n - clip_len + 1, max(1, window_stride)))
        if starts[-1] != n - clip_len:
            starts.append(n - clip_len)
        windows = [list(range(st, st + clip_len)) for st in starts]

    logit_sum = torch.zeros((n, 1, img_size, img_size), dtype=torch.float32)
    count = torch.zeros((n, 1, 1, 1), dtype=torch.float32)
    for i in range(0, len(windows), batch_clips):
        bw = windows[i : i + batch_clips]
        cb = torch.stack([torch.stack([tensors[idx] for idx in w], dim=0) for w in bw], dim=0).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s1 = model(cb)[0].float().cpu()
        for bi, w in enumerate(bw):
            used = set()
            for ti, fidx in enumerate(w):
                if n < clip_len and fidx in used:
                    continue
                used.add(fidx)
                logit_sum[fidx] += s1[bi, ti]
                count[fidx] += 1.0

    return torch.sigmoid(logit_sum / count.clamp(min=1.0)).squeeze(1).numpy()


@torch.no_grad()
def propagate_sam2_video(predictor, img_paths, anchor_indices, rgsf_probs, orig_h, orig_w, thresh=0.5):
    n = len(img_paths)
    tmp_dir = tempfile.mkdtemp(prefix="sam2_vid_")
    try:
        for i, ip in enumerate(img_paths):
            dst = os.path.join(tmp_dir, f"{i:05d}.jpg")
            if ip.lower().endswith((".jpg", ".jpeg")):
                try:
                    os.symlink(os.path.abspath(ip), dst)
                except OSError:
                    shutil.copy2(ip, dst)
            else:
                im = cv2.imread(ip, cv2.IMREAD_COLOR)
                cv2.imwrite(dst, im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            state = predictor.init_state(video_path=tmp_dir)
            for idx in anchor_indices:
                p_orig = cv2.resize(rgsf_probs[idx], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                mask_bin = (p_orig >= thresh).astype(np.uint8)
                if mask_bin.sum() < 10:
                    continue
                predictor.add_new_mask(
                    inference_state=state,
                    frame_idx=int(idx),
                    obj_id=1,
                    mask=mask_bin,
                )

            mp_logits = np.zeros((n, orig_h, orig_w), dtype=np.float32)
            mp_count = np.zeros(n, dtype=np.float32)

            start_fwd = min(anchor_indices)
            for f_idx, _, mask_logits in predictor.propagate_in_video(state, start_frame_idx=start_fwd, reverse=False):
                lg = mask_logits[0, 0].float().cpu().numpy()
                if lg.shape != (orig_h, orig_w):
                    lg = cv2.resize(lg, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                mp_logits[f_idx] += lg
                mp_count[f_idx] += 1.0

            start_rev = max(anchor_indices)
            for f_idx, _, mask_logits in predictor.propagate_in_video(state, start_frame_idx=start_rev, reverse=True):
                lg = mask_logits[0, 0].float().cpu().numpy()
                if lg.shape != (orig_h, orig_w):
                    lg = cv2.resize(lg, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                mp_logits[f_idx] += lg
                mp_count[f_idx] += 1.0

            predictor.reset_state(state)

        mp_probs = np.zeros((n, orig_h, orig_w), dtype=np.float32)
        for i in range(n):
            if mp_count[i] > 0:
                mp_probs[i] = 1.0 / (1.0 + np.exp(-np.clip(mp_logits[i] / mp_count[i], -20.0, 20.0)))
            else:
                mp_probs[i] = cv2.resize(rgsf_probs[i], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return mp_probs
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser("RGSF-Net++ + Training-Free RG-MP Evaluation")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to RGSF-Net++ checkpoint (.pt)")
    parser.add_argument("--dataset", type=str, required=True, choices=["moca", "cad", "yuv20k", "camotion"])
    parser.add_argument("--data_root", type=str, default=None, help="Root directory containing datasets (default: ./data)")
    parser.add_argument("--weights_root", type=str, default=None, help="Directory containing SAM2.1 base weights (default: ./weights)")
    parser.add_argument("--output_root", type=str, default="./outputs", help="Directory to store predictions and result JSONs")
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.70, help="Fusion weight on SAM2 RG-MP vs RGSF-Net++")
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    backbone = cfg.get("backbone", "sam2.1_l")
    img_size = cfg.get("img_size", 512)
    clip_len = cfg.get("clip_len", 5)

    model = build_rgsf_net(
        backbone=backbone,
        weights_root=args.weights_root,
        adapter_type=cfg.get("adapter_type", "msta"),
        adapter_rank=cfg.get("adapter_rank", 48),
        motion_type=cfg.get("motion_type", "mrga_v2"),
        decoder_type=cfg.get("decoder_type", "whbd_idwt"),
        mid_channels=cfg.get("mid_channels", 96),
    )
    load_trainable_checkpoint(model, args.ckpt, device="cuda")

    _ensure_sam2_path()
    from sam2.build_sam import build_sam2_video_predictor
    sam2_cfg = BACKBONE_SPECS[backbone]["cfg"]
    sam2_ckpt = resolve_backbone_ckpt(backbone, weights_root=args.weights_root)
    predictor = build_sam2_video_predictor(sam2_cfg, sam2_ckpt, device="cuda")

    pred_pure_dir = os.path.join(args.output_root, f"preds_{args.tag}_pure_mp")
    pred_fuse_dir = os.path.join(args.output_root, f"preds_{args.tag}_fused")
    os.makedirs(pred_pure_dir, exist_ok=True)
    os.makedirs(pred_fuse_dir, exist_ok=True)

    t0 = time.time()
    if args.dataset == "cad":
        cad_data = load_cad_all_frames(args.data_root)
        recs_pure, recs_fuse = [], []
        for seq, img_paths, gt_items in cad_data:
            sample = cv2.imread(img_paths[0], cv2.IMREAD_COLOR)
            h0, w0 = sample.shape[:2]
            rgsf_probs = predict_rgsf_probs_for_frames(model, img_paths, img_size=img_size, clip_len=clip_len)
            anchors, scores = select_pivotal_frames(rgsf_probs, top_k=args.top_k)
            mp_probs = propagate_sam2_video(predictor, img_paths, anchors, rgsf_probs, h0, w0)

            os.makedirs(os.path.join(pred_pure_dir, seq), exist_ok=True)
            os.makedirs(os.path.join(pred_fuse_dir, seq), exist_ok=True)
            eval_frames = []
            for fi, ip, gp, gname in gt_items:
                gt_h, gt_w = cv2.imread(gp, cv2.IMREAD_GRAYSCALE).shape[:2]
                p_mp = cv2.resize(mp_probs[fi], (gt_w, gt_h), interpolation=cv2.INTER_LINEAR)
                p_rg = cv2.resize(rgsf_probs[fi], (gt_w, gt_h), interpolation=cv2.INTER_LINEAR)
                p_fu = args.alpha * p_mp + (1.0 - args.alpha) * p_rg
                cv2.imwrite(os.path.join(pred_pure_dir, seq, gname), np.clip(np.round(p_mp * 255.0), 0, 255).astype(np.uint8))
                cv2.imwrite(os.path.join(pred_fuse_dir, seq, gname), np.clip(np.round(p_fu * 255.0), 0, 255).astype(np.uint8))
                eval_frames.append((ip, gp, gname))
            recs_pure.append(_eval_single_sequence((seq, eval_frames, os.path.join(pred_pure_dir, seq))))
            recs_fuse.append(_eval_single_sequence((seq, eval_frames, os.path.join(pred_fuse_dir, seq))))
            print(f"  [CAD {seq:16s}] anchors={anchors} | maxC={scores.max():.3f}", flush=True)

        res_pure = {"dataset": "cad", "mode": "rgmp_pure", "overall": _aggregate_records(recs_pure), "per_sequence": {r["seq"]: _aggregate_records([r]) for r in recs_pure}}
        res_fuse = {"dataset": "cad", "mode": f"rgmp_fused_a{args.alpha}", "overall": _aggregate_records(recs_fuse), "per_sequence": {r["seq"]: _aggregate_records([r]) for r in recs_fuse}}
    else:
        sequences = load_sequence_list(args.dataset, "test", use_cache_512=False, data_root=args.data_root)
        for seq, frames in sequences:
            img_paths = [ip for ip, _, _ in frames]
            sample = cv2.imread(img_paths[0], cv2.IMREAD_COLOR)
            h0, w0 = sample.shape[:2]
            rgsf_probs = predict_rgsf_probs_for_frames(model, img_paths, img_size=img_size, clip_len=clip_len)
            anchors, scores = select_pivotal_frames(rgsf_probs, top_k=args.top_k)
            mp_probs = propagate_sam2_video(predictor, img_paths, anchors, rgsf_probs, h0, w0)

            os.makedirs(os.path.join(pred_pure_dir, seq), exist_ok=True)
            os.makedirs(os.path.join(pred_fuse_dir, seq), exist_ok=True)
            for fi, (_, gp, gname) in enumerate(frames):
                gt_h, gt_w = cv2.imread(gp, cv2.IMREAD_GRAYSCALE).shape[:2]
                p_mp = cv2.resize(mp_probs[fi], (gt_w, gt_h), interpolation=cv2.INTER_LINEAR)
                p_rg = cv2.resize(rgsf_probs[fi], (gt_w, gt_h), interpolation=cv2.INTER_LINEAR)
                p_fu = args.alpha * p_mp + (1.0 - args.alpha) * p_rg
                cv2.imwrite(os.path.join(pred_pure_dir, seq, gname), np.clip(np.round(p_mp * 255.0), 0, 255).astype(np.uint8))
                cv2.imwrite(os.path.join(pred_fuse_dir, seq, gname), np.clip(np.round(p_fu * 255.0), 0, 255).astype(np.uint8))
            print(f"  [{args.dataset} {seq:28s}] n={len(frames):3d} anchors={anchors} | maxC={scores.max():.3f}", flush=True)

        res_pure = evaluate_predictions(args.dataset, pred_pure_dir, split="test", num_workers=args.num_workers, data_root=args.data_root)
        res_fuse = evaluate_predictions(args.dataset, pred_fuse_dir, split="test", num_workers=args.num_workers, data_root=args.data_root)

    out_dir = os.path.join(args.output_root, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"eval_{args.tag}_pure_mp.json"), "w", encoding="utf-8") as f:
        json.dump(res_pure, f, indent=2)
    with open(os.path.join(out_dir, f"eval_{args.tag}_fused.json"), "w", encoding="utf-8") as f:
        json.dump(res_fuse, f, indent=2)

    print(f"\nDone in {(time.time()-t0):.1f}s:")
    print("  " + format_metrics_line(f"{args.tag}_pure_mp", res_pure["overall"]))
    print("  " + format_metrics_line(f"{args.tag}_fused", res_fuse["overall"]))


if __name__ == "__main__":
    main()
