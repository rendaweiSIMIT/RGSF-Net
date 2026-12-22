import argparse
import json
import os
import time
from typing import Optional

import cv2
import numpy as np
import torch

from datasets import IMAGENET_MEAN, IMAGENET_STD, get_data_root, load_cad_all_frames, load_sequence_list
from metrics import evaluate_predictions
from models import build_rgsf_net


def load_trainable_checkpoint(model: torch.nn.Module, ckpt_path: str, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    missing_trainable = [k for k in missing if k in trainable_names]
    if missing_trainable:
        raise RuntimeError(f"Missing trainable keys in {ckpt_path}: {missing_trainable[:10]}")
    if unexpected:
        print(f"Warning: Unexpected keys in {ckpt_path}: {unexpected[:5]}")
    model.to(device)
    model.eval()
    return ckpt


def _preprocess_frame(img_bgr: np.ndarray, img_size: int) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    norm = ((rgb.astype(np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1).contiguous()


@torch.no_grad()
def _predict_sequence_probs(model, tensors, img_size, clip_len, window_stride, batch_clips, use_tta, device):
    n = len(tensors)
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
        batch_w = windows[i : i + batch_clips]
        clip_batch = torch.stack(
            [torch.stack([tensors[idx] for idx in w], dim=0) for w in batch_w], dim=0
        ).to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = model(clip_batch)
            s1 = preds[0].float()
            if use_tta:
                preds_flip = model(torch.flip(clip_batch, dims=[-1]))
                s1_flip = torch.flip(preds_flip[0].float(), dims=[-1])
                s1 = 0.5 * (s1 + s1_flip)

        s1_cpu = s1.cpu()
        for bi, w in enumerate(batch_w):
            used = set()
            for ti, fidx in enumerate(w):
                if n < clip_len and fidx in used:
                    continue
                used.add(fidx)
                logit_sum[fidx] += s1_cpu[bi, ti]
                count[fidx] += 1.0

    return torch.sigmoid(logit_sum / count.clamp(min=1.0)).numpy()


@torch.no_grad()
def run_inference_on_dataset(
    model: torch.nn.Module,
    dataset_name: str,
    pred_root: str,
    split: str = "test",
    img_size: int = 512,
    clip_len: int = 5,
    window_stride: int = 2,
    batch_clips: int = 8,
    use_tta: bool = False,
    device: str = "cuda",
    data_root: Optional[str] = None,
):
    """Overlapping sliding-window inference saving 8-bit PNG predictions at original GT resolution."""
    model.eval()
    dr = get_data_root(data_root)
    os.makedirs(pred_root, exist_ok=True)
    t0 = time.time()
    total_frames = 0

    if dataset_name == "cad":
        for seq_name, all_img_paths, gt_items in load_cad_all_frames(dr):
            seq_out = os.path.join(pred_root, seq_name)
            os.makedirs(seq_out, exist_ok=True)
            tensors = [_preprocess_frame(cv2.imread(ip, cv2.IMREAD_COLOR), img_size) for ip in all_img_paths]
            total_frames += len(tensors)
            probs = _predict_sequence_probs(model, tensors, img_size, clip_len, window_stride, batch_clips, use_tta, device)
            for fi, _, gt_path, mask_name in gt_items:
                h0, w0 = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE).shape[:2]
                p_map = probs[fi, 0]
                if (p_map.shape[0], p_map.shape[1]) != (h0, w0):
                    p_map = cv2.resize(p_map, (w0, h0), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(os.path.join(seq_out, mask_name), np.clip(np.round(p_map * 255.0), 0, 255).astype(np.uint8))
        dt = time.time() - t0
        return {"total_frames": total_frames, "infer_sec": dt, "end2end_fps": total_frames / max(dt, 1e-6)}

    sequences = load_sequence_list(dataset_name, split, use_cache_512=False, data_root=dr)
    cbase = os.environ.get("RGSF_CACHE_512_ROOT") or os.path.join(os.path.dirname(dr) or ".", "data_512")
    cache_root = os.path.join(cbase, dataset_name, split)
    use_cache = (img_size <= 512) and os.path.isdir(cache_root)

    for seq_name, frames in sequences:
        seq_out = os.path.join(pred_root, seq_name)
        os.makedirs(seq_out, exist_ok=True)
        n = len(frames)
        total_frames += n

        tensors, orig_sizes, mask_names = [], [], []
        for img_path, gt_path, mask_name in frames:
            gt_h, gt_w = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE).shape[:2]
            orig_sizes.append((gt_h, gt_w))
            if use_cache:
                stem = os.path.splitext(mask_name)[0]
                c_img = os.path.join(cache_root, seq_name, "Imgs", stem + ".jpg")
                im = cv2.imread(c_img if os.path.exists(c_img) else img_path, cv2.IMREAD_COLOR)
            else:
                im = cv2.imread(img_path, cv2.IMREAD_COLOR)
            tensors.append(_preprocess_frame(im, img_size))
            mask_names.append(mask_name)

        probs = _predict_sequence_probs(model, tensors, img_size, clip_len, window_stride, batch_clips, use_tta, device)
        for fi in range(n):
            h0, w0 = orig_sizes[fi]
            p_map = probs[fi, 0]
            if (p_map.shape[0], p_map.shape[1]) != (h0, w0):
                p_map = cv2.resize(p_map, (w0, h0), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(os.path.join(seq_out, mask_names[fi]), np.clip(np.round(p_map * 255.0), 0, 255).astype(np.uint8))

    dt = time.time() - t0
    return {"total_frames": total_frames, "infer_sec": dt, "end2end_fps": total_frames / max(dt, 1e-6)}


@torch.no_grad()
def measure_model_efficiency(model: torch.nn.Module, img_size: int = 512, clip_len: int = 5, device: str = "cuda"):
    """Measures trainable/total parameters, GFLOPs/frame (via fvcore), and pure GPU forward FPS."""
    model.eval()
    summary = model.parameter_summary()
    dummy = torch.randn(1, clip_len, 3, img_size, img_size, device=device)

    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(dummy)
    torch.cuda.synchronize()

    iters = 50
    t0 = time.time()
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(dummy)
    torch.cuda.synchronize()
    dt = time.time() - t0
    summary["gpu_fps"] = round((iters * clip_len) / dt, 2)

    try:
        from fvcore.nn import FlopCountAnalysis

        flops_analyzer = FlopCountAnalysis(model, dummy)
        flops_analyzer.unsupported_ops_warnings(False)
        flops_analyzer.uncalled_modules_warnings(False)
        total_macs = flops_analyzer.total()
        summary["gmacs_per_frame"] = round(total_macs / clip_len / 1e9, 3)
        summary["gflops_per_frame"] = round(2.0 * total_macs / clip_len / 1e9, 3)
    except Exception as e:
        summary["flops_error"] = repr(e)

    return summary


def format_metrics_line(tag: str, m: dict) -> str:
    return (
        f"[{tag}] S_a={m['Smeasure']:.4f} | wF={m['wFmeasure']:.4f} | "
        f"mEm={m['meanEm']:.4f} | MAE={m['MAE']:.4f} | "
        f"mDice={m['meanDice']:.4f} | mIoU={m['meanIoU']:.4f} | dtSSD={m['dtSSD']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser("RGSF-Net++ End-to-End Evaluation")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to RGSF-Net++ checkpoint (.pt)")
    parser.add_argument("--dataset", type=str, required=True, choices=["camotion", "yuv20k", "moca", "cad"])
    parser.add_argument("--data_root", type=str, default=None, help="Root directory containing datasets (default: ./data)")
    parser.add_argument("--weights_root", type=str, default=None, help="Directory containing SAM2.1 base weights (default: ./weights)")
    parser.add_argument("--pred_dir", type=str, required=True, help="Output folder for predicted 8-bit PNG masks")
    parser.add_argument("--out_json", type=str, required=True, help="Output JSON path for quantitative metrics")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--adapter_type", type=str, default=None)
    parser.add_argument("--adapter_rank", type=int, default=None)
    parser.add_argument("--motion_type", type=str, default=None)
    parser.add_argument("--decoder_type", type=str, default=None)
    parser.add_argument("--mid_channels", type=int, default=None)
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--clip_len", type=int, default=None)
    parser.add_argument("--window_stride", type=int, default=2)
    parser.add_argument("--batch_clips", type=int, default=8)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--measure_efficiency", action="store_true")
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    ckpt_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt_meta.get("config", {}) if isinstance(ckpt_meta, dict) else {}

    backbone = args.backbone or cfg.get("backbone", "sam2.1_l")
    adapter_type = args.adapter_type or cfg.get("adapter_type", "msta")
    adapter_rank = args.adapter_rank or cfg.get("adapter_rank", 48)
    motion_type = args.motion_type or cfg.get("motion_type", "mrga_v2")
    decoder_type = args.decoder_type or cfg.get("decoder_type", "whbd_idwt")
    mid_channels = args.mid_channels or cfg.get("mid_channels", 96)
    img_size = args.img_size or cfg.get("img_size", 512)
    clip_len = args.clip_len or cfg.get("clip_len", 5)

    model = build_rgsf_net(
        backbone=backbone,
        weights_root=args.weights_root,
        adapter_type=adapter_type,
        adapter_rank=adapter_rank,
        motion_type=motion_type,
        decoder_type=decoder_type,
        mid_channels=mid_channels,
    )
    load_trainable_checkpoint(model, args.ckpt, device="cuda")

    inf_info = run_inference_on_dataset(
        model,
        dataset_name=args.dataset,
        pred_root=args.pred_dir,
        split="test",
        img_size=img_size,
        clip_len=clip_len,
        window_stride=args.window_stride,
        batch_clips=args.batch_clips,
        use_tta=args.tta,
        data_root=args.data_root,
    )
    res = evaluate_predictions(
        args.dataset,
        args.pred_dir,
        split="test",
        num_workers=args.num_workers,
        data_root=args.data_root,
    )
    res["inference"] = inf_info
    res["model_config"] = {
        "backbone": backbone,
        "adapter_type": adapter_type,
        "adapter_rank": adapter_rank,
        "motion_type": motion_type,
        "decoder_type": decoder_type,
        "mid_channels": mid_channels,
        "img_size": img_size,
        "clip_len": clip_len,
        "tta": args.tta,
    }
    if args.measure_efficiency:
        res["efficiency"] = measure_model_efficiency(model, img_size=img_size, clip_len=clip_len)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(format_metrics_line(f"{args.dataset} ({os.path.basename(args.ckpt)})", res["overall"]))
    if "by_attribute" in res:
        print("CAMotion Attributes (mIoU / wF / S_a):")
        for k, v in res["by_attribute"].items():
            print(f"  {k:2s}: mIoU={v['meanIoU']:.4f} | wF={v['wFmeasure']:.4f} | S_a={v['Smeasure']:.4f}")
    if "efficiency" in res:
        print("Efficiency:", res["efficiency"])


if __name__ == "__main__":
    main()
