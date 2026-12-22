import argparse
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import VCODClipDataset
from evaluate import format_metrics_line, run_inference_on_dataset
from metrics import evaluate_predictions
from models import RGSFCompositeLoss, build_rgsf_net


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_trainable_state_dict(model: torch.nn.Module) -> dict:
    """Extracts only trainable adapter/decoder parameters + BatchNorm running buffers (~38.7 MB)."""
    keep = {}
    trainable_params = {n for n, p in model.named_parameters() if p.requires_grad}
    buffers = {n for n, _ in model.named_buffers()}
    for k, v in model.state_dict().items():
        if k in trainable_params or (k in buffers and not k.startswith("encoder.pos_embed")):
            keep[k] = v.detach().cpu()
    return keep


def atomic_save(obj: dict, local_path: str, backup_path: str = None):
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    tmp_local = local_path + ".tmp"
    torch.save(obj, tmp_local)
    os.replace(tmp_local, local_path)
    if backup_path and os.path.abspath(backup_path) != os.path.abspath(local_path):
        os.makedirs(os.path.dirname(os.path.abspath(backup_path)), exist_ok=True)
        tmp_bk = backup_path + ".tmp"
        shutil.copy2(local_path, tmp_bk)
        os.replace(tmp_bk, backup_path)


class TrainableEMA:
    """Exponential Moving Average over trainable parameters only."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone().float()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def apply_to(self, model: torch.nn.Module):
        self.backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = p.detach().clone()
                p.data.copy_(self.shadow[name].to(p.dtype))

    def restore(self, model: torch.nn.Module):
        for name, p in model.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = {}


def build_lr_lambda(warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 0.005):
    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def main():
    parser = argparse.ArgumentParser("RGSF-Net++ Training")
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True, choices=["camotion", "yuv20k", "moca", "cod_train"])
    parser.add_argument("--eval_dataset", type=str, default=None, choices=["camotion", "yuv20k", "moca", "cad"])
    parser.add_argument("--data_root", type=str, default=None, help="Dataset root directory (default: ./data)")
    parser.add_argument("--weights_root", type=str, default=None, help="SAM2.1 base weights root (default: ./weights)")
    parser.add_argument("--backbone", type=str, default="sam2.1_l", choices=["sam2_b+", "sam2_l", "sam2.1_b+", "sam2.1_l"])
    parser.add_argument("--adapter_type", type=str, default="msta", choices=["static", "msta_d1", "msta"])
    parser.add_argument("--adapter_rank", type=int, default=48)
    parser.add_argument("--motion_type", type=str, default="mrga_v2", choices=["none", "diff_add", "mrga_d1", "mrga", "mrga_v2"])
    parser.add_argument("--decoder_type", type=str, default="whbd_idwt", choices=["unet", "whbd_no_u", "whbd", "whbd_idwt"])
    parser.add_argument("--mid_channels", type=int, default=96)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--clip_len", type=int, default=5)
    parser.add_argument("--clip_stride", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--spatial_lr_scale", type=float, default=1.0, help="Anti-forgetting LR multiplier for Stage-1 pretrained spatial weights")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gamma_edge", type=float, default=0.5)
    parser.add_argument("--gamma_ual", type=float, default=0.2)
    parser.add_argument("--gamma_temp", type=float, default=0.3)
    parser.add_argument("--p_static", type=float, default=0.10)
    parser.add_argument("--ema", type=float, default=0.995)
    parser.add_argument("--eval_every", type=int, default=3)
    parser.add_argument("--eval_workers", type=int, default=8)
    parser.add_argument("--eval_window_stride", type=int, default=2)
    parser.add_argument("--grad_checkpoint", action="store_true")
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init_from", type=str, default=None, help="Optional Stage-1 checkpoint for Stage-2 fine-tuning")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output_root", type=str, default="./outputs")
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    run_dir = os.path.join(args.output_root, args.exp_name)
    pred_dir = os.path.join(run_dir, "preds_eval")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    res_dir = os.path.join(run_dir, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    train_ds = VCODClipDataset(
        args.dataset,
        split="train",
        img_size=args.img_size,
        clip_len=args.clip_len,
        clip_stride=args.clip_stride,
        p_static=args.p_static if args.clip_len > 1 else 0.0,
        data_root=args.data_root,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    model = build_rgsf_net(
        backbone=args.backbone,
        weights_root=args.weights_root,
        adapter_type=args.adapter_type,
        adapter_rank=args.adapter_rank,
        motion_type=args.motion_type,
        decoder_type=args.decoder_type,
        mid_channels=args.mid_channels,
        grad_checkpoint=args.grad_checkpoint,
    ).cuda()

    if args.init_from and os.path.exists(args.init_from):
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(st, strict=False)
        print(f"Loaded initial weights from {args.init_from}", flush=True)

    ps = model.parameter_summary()
    print(
        f"=== EXP: {args.exp_name} | DS: {args.dataset} ({len(train_ds)} clips) | "
        f"Backbone: {args.backbone} | {args.adapter_type}/{args.motion_type}/{args.decoder_type} | "
        f"Params: {ps['trainable_M']:.3f}M / {ps['total_M']:.2f}M ({ps['trainable_pct']:.2f}%) ===",
        flush=True,
    )

    criterion = RGSFCompositeLoss(
        gamma_edge=args.gamma_edge,
        gamma_ual=args.gamma_ual,
        gamma_temp=args.gamma_temp,
    ).cuda()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if args.spatial_lr_scale != 1.0:
        temporal_params, spatial_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("mrga") or "dwconv_d" in name:
                temporal_params.append(p)
            else:
                spatial_params.append(p)
        param_groups = [
            {"params": temporal_params, "lr": args.lr},
            {"params": spatial_params, "lr": args.lr * args.spatial_lr_scale},
        ]
        print(
            f"  Differential LR: temporal ({sum(p.numel() for p in temporal_params)/1e6:.2f}M) @ {args.lr:.1e}, "
            f"spatial ({sum(p.numel() for p in spatial_params)/1e6:.2f}M) @ {args.lr * args.spatial_lr_scale:.1e}",
            flush=True,
        )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(args.warmup_epochs, args.epochs)
    )
    ema = TrainableEMA(model, decay=args.ema) if args.ema > 0 else None

    start_epoch = 0
    best_miou = -1.0
    history = []

    latest_ckpt = os.path.join(ckpt_dir, "latest.pt")
    best_ckpt = os.path.join(ckpt_dir, "best.pt")

    if args.resume and os.path.exists(latest_ckpt):
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if ema is not None and "ema" in ck:
            for k, v in ck["ema"].items():
                if k in ema.shadow:
                    ema.shadow[k] = v.to(ema.shadow[k].device, dtype=ema.shadow[k].dtype)
        start_epoch = ck["epoch"] + 1
        best_miou = ck.get("best_miou", -1.0)
        history = ck.get("history", [])
        print(f"Resumed from {latest_ckpt} at epoch {start_epoch} (best_mIoU={best_miou:.4f})", flush=True)

    config_dict = vars(args).copy()
    config_dict["param_summary"] = ps
    total_steps = args.epochs * len(train_loader)
    global_step = start_epoch * len(train_loader)
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t_ep = time.time()
        loss_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            imgs = batch["images"].cuda(non_blocking=True)
            masks = batch["masks"].cuda(non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            progress = float(global_step) / float(max(1, total_steps))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = model(imgs)
                loss, _ = criterion(preds, masks, progress=progress)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            loss_sum += float(loss.detach())
            n_batches += 1
            global_step += 1

        scheduler.step()
        avg_loss = loss_sum / max(1, n_batches)
        ep_sec = time.time() - t_ep
        lr_now = optimizer.param_groups[0]["lr"]
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"Epoch {epoch+1:02d}/{args.epochs:02d} | loss={avg_loss:.4f} | "
            f"lr={lr_now:.2e} | {ep_sec:.1f}s | peak_vram={peak_gb:.1f}GB",
            flush=True,
        )

        rec = {"epoch": epoch + 1, "loss": avg_loss, "lr": lr_now, "sec": round(ep_sec, 1), "peak_vram_gb": round(peak_gb, 2)}

        do_eval = ((epoch + 1) % args.eval_every == 0) or ((epoch + 1) == args.epochs)
        if do_eval:
            eval_ds = args.eval_dataset or ("moca" if args.dataset == "cod_train" else args.dataset)
            if ema is not None:
                ema.apply_to(model)
            run_inference_on_dataset(
                model,
                dataset_name=eval_ds,
                pred_root=pred_dir,
                split="test",
                img_size=args.img_size,
                clip_len=args.clip_len,
                window_stride=args.eval_window_stride,
                batch_clips=max(8, args.batch_size),
                data_root=args.data_root,
            )
            ev = evaluate_predictions(eval_ds, pred_dir, split="test", num_workers=args.eval_workers, data_root=args.data_root)
            ov = ev["overall"]
            rec["eval"] = ov
            print("  " + format_metrics_line(f"EP{epoch+1:02d}", ov), flush=True)

            if ov["meanIoU"] > best_miou:
                best_miou = ov["meanIoU"]
                best_state = {
                    "epoch": epoch,
                    "best_miou": best_miou,
                    "metrics": ev,
                    "config": config_dict,
                    "model": get_trainable_state_dict(model),
                }
                atomic_save(best_state, best_ckpt)
                with open(os.path.join(res_dir, f"{args.exp_name}_best.json"), "w", encoding="utf-8") as f:
                    json.dump({"config": config_dict, "metrics": ev}, f, indent=2)
                print(f"  New BEST mIoU={best_miou:.4f} saved to {best_ckpt}", flush=True)
            if ema is not None:
                ema.restore(model)

        history.append(rec)

        if do_eval:
            latest_state = {
                "epoch": epoch,
                "best_miou": best_miou,
                "history": history,
                "config": config_dict,
                "model": get_trainable_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            if ema is not None:
                latest_state["ema"] = {k: v.detach().cpu() for k, v in ema.shadow.items()}
            atomic_save(latest_state, latest_ckpt)

    hist_path = os.path.join(res_dir, f"{args.exp_name}_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"config": config_dict, "best_miou": best_miou, "history": history}, f, indent=2)
    print(f"Training finished for {args.exp_name}! Best mIoU={best_miou:.4f}", flush=True)


if __name__ == "__main__":
    main()
