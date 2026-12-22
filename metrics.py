import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

for _p in ("./third_party/PySODMetrics", "/content/refs/PySODMetrics"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from py_sod_metrics import (
    DICEHandler,
    Emeasure,
    FmeasureHandler,
    FmeasureV2,
    IOUHandler,
    MAE,
    Smeasure,
    WeightedFmeasure,
)

from datasets import get_data_root, load_sequence_list


def _eval_single_sequence(args: Tuple[str, List[Tuple[str, str, str]], str]):
    """Evaluates one sequence and returns raw per-frame arrays for exact overall aggregation."""
    seq_name, frames, pred_seq_dir = args

    sm = Smeasure()
    wfm = WeightedFmeasure()
    em = Emeasure()
    mae = MAE()
    fms = FmeasureV2()
    fms.add_handler(
        "fmeasure",
        FmeasureHandler(with_dynamic=True, with_adaptive=True, with_binary=False, beta=0.3),
    )
    fms.add_handler(
        "iou",
        IOUHandler(with_dynamic=True, with_adaptive=True, with_binary=False),
    )
    fms.add_handler(
        "dice",
        DICEHandler(with_dynamic=True, with_adaptive=False, with_binary=False),
    )

    dtssd_vals = []
    prev_pred_f = None
    prev_gt_f = None

    for _, gt_path, mask_name in frames:
        pred_path = os.path.join(pred_seq_dir, mask_name)
        if not os.path.exists(pred_path):
            stem = os.path.splitext(mask_name)[0]
            alt = os.path.join(pred_seq_dir, stem + ".png")
            if os.path.exists(alt):
                pred_path = alt
            else:
                raise FileNotFoundError(f"Missing prediction: {pred_path}")

        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        sm.step(pred=pred, gt=gt)
        wfm.step(pred=pred, gt=gt)
        em.step(pred=pred, gt=gt)
        mae.step(pred=pred, gt=gt)
        fms.step(pred=pred, gt=gt)

        pred_f = pred.astype(np.float32) / 255.0
        gt_f = (gt >= 128).astype(np.float32)
        if prev_pred_f is not None:
            dp = pred_f - prev_pred_f
            dg = gt_f - prev_gt_f
            dtssd_vals.append(float(np.sqrt(np.mean((dp - dg) ** 2))))
        prev_pred_f = pred_f
        prev_gt_f = gt_f

    sm_arr = np.asarray(sm.sms, dtype=np.float64)
    wfm_arr = np.asarray(wfm.weighted_fms, dtype=np.float64)
    mae_arr = np.asarray(mae.maes, dtype=np.float64)
    em_adp_arr = np.asarray(em.adaptive_ems, dtype=np.float64)
    em_cur_arr = np.asarray(em.changeable_ems, dtype=np.float64)

    fm_res = fms._metric_handlers["fmeasure"]
    iou_res = fms._metric_handlers["iou"]
    dice_res = fms._metric_handlers["dice"]

    return {
        "seq": seq_name,
        "n_frames": len(frames),
        "sm": sm_arr,
        "wfm": wfm_arr,
        "mae": mae_arr,
        "em_adp": em_adp_arr,
        "em_cur": em_cur_arr,
        "fm_adp": np.asarray(fm_res.adaptive_results, dtype=np.float64),
        "fm_dyn": np.asarray(fm_res.dynamic_results, dtype=np.float64),
        "iou_dyn": np.asarray(iou_res.dynamic_results, dtype=np.float64),
        "dice_dyn": np.asarray(dice_res.dynamic_results, dtype=np.float64),
        "dtssd": np.asarray(dtssd_vals, dtype=np.float64),
    }


def _aggregate_records(records: List[dict]) -> Dict[str, float]:
    sm = np.concatenate([r["sm"] for r in records])
    wfm = np.concatenate([r["wfm"] for r in records])
    mae = np.concatenate([r["mae"] for r in records])
    em_adp = np.concatenate([r["em_adp"] for r in records])
    em_cur = np.concatenate([r["em_cur"] for r in records], axis=0)
    fm_adp = np.concatenate([r["fm_adp"] for r in records])
    fm_dyn = np.concatenate([r["fm_dyn"] for r in records], axis=0)
    iou_dyn = np.concatenate([r["iou_dyn"] for r in records], axis=0)
    dice_dyn = np.concatenate([r["dice_dyn"] for r in records], axis=0)
    dtssd_list = [r["dtssd"] for r in records if len(r["dtssd"]) > 0]
    dtssd = float(np.concatenate(dtssd_list).mean()) if dtssd_list else 0.0

    em_curve_mean = em_cur.mean(axis=0)
    fm_curve_mean = fm_dyn.mean(axis=0)
    iou_curve_mean = iou_dyn.mean(axis=0)
    dice_curve_mean = dice_dyn.mean(axis=0)

    return {
        "Smeasure": float(sm.mean()),
        "wFmeasure": float(wfm.mean()),
        "MAE": float(mae.mean()),
        "adpEm": float(em_adp.mean()),
        "meanEm": float(em_curve_mean.mean()),
        "maxEm": float(em_curve_mean.max()),
        "adpFm": float(fm_adp.mean()),
        "meanFm": float(fm_curve_mean.mean()),
        "maxFm": float(fm_curve_mean.max()),
        "meanDice": float(dice_curve_mean.mean()),
        "maxDice": float(dice_curve_mean.max()),
        "meanIoU": float(iou_curve_mean.mean()),
        "maxIoU": float(iou_curve_mean.max()),
        "dtSSD": dtssd,
        "n_frames": int(len(sm)),
        "n_seqs": int(len(records)),
    }


def load_camotion_attributes(data_root: Optional[str] = None) -> Dict[str, List[str]]:
    dr = get_data_root(data_root)
    candidates = [
        os.path.join(dr, "CAMotion", "attributes_per_sequence.txt"),
        os.path.join(dr, "CAMotion", "CAMotion", "attributes_per_sequence.txt"),
        "./third_party/CAMotion/attributes_per_sequence.txt",
        "/content/refs/CAMotion/attributes_per_sequence.txt",
    ]
    attr_file = next((p for p in candidates if os.path.exists(p)), None)
    mapping = {}
    if not attr_file:
        return mapping
    with open(attr_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            seq = parts[0]
            attrs = [a.strip() for a in parts[1].split(",") if a.strip()] if len(parts) > 1 else []
            mapping[seq] = attrs
    return mapping


def evaluate_predictions(
    dataset_name: str,
    pred_root: str,
    split: str = "test",
    num_workers: int = 8,
    save_json: Optional[str] = None,
    data_root: Optional[str] = None,
) -> dict:
    """Official-aligned evaluation across all sequences (+ CAMotion 8-attribute breakdown)."""
    sequences = load_sequence_list(dataset_name, split, data_root=data_root)
    tasks = [(seq, frames, os.path.join(pred_root, seq)) for seq, frames in sequences]

    if num_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(num_workers, len(tasks))) as ex:
            records = list(ex.map(_eval_single_sequence, tasks))
    else:
        records = [_eval_single_sequence(t) for t in tasks]

    overall = _aggregate_records(records)
    per_seq = {r["seq"]: _aggregate_records([r]) for r in records}

    out = {
        "dataset": dataset_name,
        "split": split,
        "overall": overall,
        "per_sequence": per_seq,
    }

    if dataset_name == "camotion":
        attr_map = load_camotion_attributes(data_root=data_root)
        if attr_map:
            attr_names = ["UE", "OC", "SC", "SO", "MB", "MO", "BO", "OV"]
            by_attr = {}
            for attr in attr_names:
                sub_recs = [r for r in records if attr in attr_map.get(r["seq"], [])]
                if sub_recs:
                    by_attr[attr] = _aggregate_records(sub_recs)
            out["by_attribute"] = by_attr

    if save_json:
        os.makedirs(os.path.dirname(os.path.abspath(save_json)), exist_ok=True)
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    return out
