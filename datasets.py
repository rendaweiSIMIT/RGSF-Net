import os
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_data_root(data_root: Optional[str] = None) -> str:
    if data_root:
        return data_root
    env_root = os.environ.get("RGSF_DATA_ROOT")
    if env_root:
        return env_root
    if os.path.isdir("./data"):
        return "./data"
    if os.path.isdir("/content/data"):
        return "/content/data"
    return "./data"


def _resolve_existing(candidates: List[str]) -> str:
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def get_dataset_paths(dataset_name: str, data_root: Optional[str] = None) -> dict:
    dr = get_data_root(data_root)
    if dataset_name == "camotion":
        return {
            "train": _resolve_existing([
                os.path.join(dr, "CAMotion", "TrainDataset_per_sq"),
                os.path.join(dr, "CAMotion", "CAMotion", "TrainDataset_per_sq"),
            ]),
            "test": _resolve_existing([
                os.path.join(dr, "CAMotion", "TestDataset_per_sq"),
                os.path.join(dr, "CAMotion", "CAMotion", "TestDataset_per_sq"),
            ]),
            "split_file": None,
        }
    if dataset_name == "moca":
        return {
            "train": _resolve_existing([
                os.path.join(dr, "MoCA-Mask", "TrainDataset_per_sq"),
                os.path.join(dr, "MoCA_Video", "TrainDataset_per_sq"),
            ]),
            "test": _resolve_existing([
                os.path.join(dr, "MoCA-Mask", "TestDataset_per_sq"),
                os.path.join(dr, "MoCA_Video", "TestDataset_per_sq"),
            ]),
            "split_file": None,
        }
    if dataset_name == "yuv20k":
        yroot = os.path.join(dr, "YUV20K")
        return {
            "train": yroot,
            "test": yroot,
            "split_file": {
                "train": os.path.join(yroot, "train_list.txt"),
                "test": os.path.join(yroot, "test_list.txt"),
            },
        }
    if dataset_name == "cad":
        croot = _resolve_existing([
            os.path.join(dr, "CAD", "CamouflagedAnimalDataset"),
            os.path.join(dr, "CamouflagedAnimalDataset"),
            os.path.join(dr, "CAD"),
        ])
        return {"root": croot}
    if dataset_name == "cod_train":
        croot = _resolve_existing([
            os.path.join(dr, "COD_Train", "TrainValDataset"),
            os.path.join(dr, "COD_Train", "Dataset", "TrainValDataset"),
            os.path.join(dr, "COD_Train"),
        ])
        return {"root": croot}
    raise ValueError(f"Unknown dataset: {dataset_name}")


def load_cad_all_frames(data_root: Optional[str] = None):
    """Returns [(seq, all_rgb_paths, [(frame_idx_in_all, rgb_path, gt_path, gt_filename), ...]), ...]."""
    cad_root = get_dataset_paths("cad", data_root)["root"]
    mask_base = os.path.join(cad_root, "converted_mask")
    orig_base = os.path.join(cad_root, "original_data")
    seqs = sorted([d for d in os.listdir(mask_base) if os.path.isdir(os.path.join(mask_base, d))])
    out = []
    for seq in seqs:
        gt_dir = os.path.join(mask_base, seq, "groundtruth")
        fr_dir = os.path.join(orig_base, seq, "frames")
        all_imgs = sorted([f for f in os.listdir(fr_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
        gt_files = sorted([f for f in os.listdir(gt_dir) if f.lower().endswith(".png")])
        img_paths = [os.path.join(fr_dir, f) for f in all_imgs]
        num_to_idx = {os.path.splitext(f)[0]: i for i, f in enumerate(all_imgs)}
        gt_items = []
        for gf in gt_files:
            num = os.path.splitext(gf)[0].split("_")[-1]
            if num in num_to_idx:
                idx = num_to_idx[num]
                gt_items.append((idx, img_paths[idx], os.path.join(gt_dir, gf), gf))
        out.append((seq, img_paths, gt_items))
    return out


def load_sequence_list(
    dataset_name: str,
    split: str = "test",
    use_cache_512: bool = False,
    data_root: Optional[str] = None,
    cache_root_base: Optional[str] = None,
) -> List[Tuple[str, List[Tuple[str, str, str]]]]:
    """Returns list of (seq_name, [(img_path, gt_path, mask_filename), ...])."""
    dr = get_data_root(data_root)
    cbase = cache_root_base or os.environ.get("RGSF_CACHE_512_ROOT") or os.path.join(os.path.dirname(dr) or ".", "data_512")

    if dataset_name == "cod_train":
        cache_dir = os.path.join(cbase, "cod_train", "train")
        if use_cache_512 and os.path.isdir(os.path.join(cache_dir, "Imgs")):
            img_dir = os.path.join(cache_dir, "Imgs")
            gt_dir = os.path.join(cache_dir, "GT")
        else:
            croot = get_dataset_paths("cod_train", dr)["root"]
            img_dir = os.path.join(croot, "Imgs")
            gt_dir = os.path.join(croot, "GT")
        img_map = {
            os.path.splitext(f)[0]: os.path.join(img_dir, f)
            for f in os.listdir(img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        }
        sequences = []
        for gf in sorted(os.listdir(gt_dir)):
            if not gf.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            stem = os.path.splitext(gf)[0]
            if stem in img_map:
                sequences.append((stem, [(img_map[stem], os.path.join(gt_dir, gf), gf)]))
        return sequences

    if dataset_name == "cad":
        cad_seqs = load_cad_all_frames(dr)
        return [(seq, [(ip, gp, gname) for _, ip, gp, gname in gt_items]) for seq, _, gt_items in cad_seqs]

    cache_root = os.path.join(cbase, dataset_name, split)
    if use_cache_512 and os.path.isdir(cache_root):
        seq_names = sorted(
            [d for d in os.listdir(cache_root) if os.path.isdir(os.path.join(cache_root, d))]
        )
        sequences = []
        for seq in seq_names:
            img_dir = os.path.join(cache_root, seq, "Imgs")
            gt_dir = os.path.join(cache_root, seq, "GT")
            gt_files = sorted([f for f in os.listdir(gt_dir) if f.lower().endswith(".png")])
            frames = []
            for gf in gt_files:
                stem = os.path.splitext(gf)[0]
                cand_jpg = os.path.join(img_dir, stem + ".jpg")
                cand_png = os.path.join(img_dir, stem + ".png")
                frames.append((cand_jpg if os.path.exists(cand_jpg) else cand_png, os.path.join(gt_dir, gf), gf))
            if frames:
                sequences.append((seq, frames))
        return sequences

    cfg = get_dataset_paths(dataset_name, dr)
    root = cfg[split]
    if cfg["split_file"] is not None:
        with open(cfg["split_file"][split], "r", encoding="utf-8") as f:
            seq_names = sorted([line.strip() for line in f if line.strip()])
    else:
        seq_names = sorted(
            [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
        )

    sequences = []
    for seq in seq_names:
        img_dir = os.path.join(root, seq, "Imgs")
        gt_dir = os.path.join(root, seq, "GT")
        gt_files = sorted(
            [f for f in os.listdir(gt_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        )
        img_map = {}
        for f in os.listdir(img_dir):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                img_map[os.path.splitext(f)[0]] = os.path.join(img_dir, f)

        frames = []
        for gf in gt_files:
            stem = os.path.splitext(gf)[0]
            if stem not in img_map:
                raise FileNotFoundError(f"Missing image for GT {seq}/{gf}")
            frames.append((img_map[stem], os.path.join(gt_dir, gf), gf))
        if frames:
            sequences.append((seq, frames))
    return sequences


def _read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Failed to read mask: {path}")
    return (m >= 128).astype(np.float32)


class VCODClipDataset(Dataset):
    """Video clip dataset with temporally consistent augmentations and stationary-clip simulation."""

    def __init__(
        self,
        dataset_name: str,
        split: str = "train",
        img_size: int = 512,
        clip_len: int = 5,
        clip_stride: int = 3,
        p_hflip: float = 0.5,
        p_crop: float = 0.5,
        p_color: float = 0.5,
        p_reverse: float = 0.3,
        p_static: float = 0.10,
        data_root: Optional[str] = None,
    ):
        super().__init__()
        self.dataset_name = dataset_name
        self.split = split
        self.img_size = img_size
        self.clip_len = clip_len
        self.is_train = split == "train"
        self.p_hflip = p_hflip
        self.p_crop = p_crop
        self.p_color = p_color
        self.p_reverse = p_reverse
        self.p_static = p_static

        self.sequences = load_sequence_list(
            dataset_name, split, use_cache_512=(img_size <= 512), data_root=data_root
        )
        self.clips: List[Tuple[int, int, int]] = []

        for s_idx, (_, frames) in enumerate(self.sequences):
            n = len(frames)
            if clip_len == 1:
                for i in range(0, n, max(1, clip_stride)):
                    self.clips.append((s_idx, i, n))
            else:
                if n <= clip_len:
                    self.clips.append((s_idx, 0, n))
                else:
                    starts = list(range(0, n - clip_len + 1, clip_stride))
                    if starts[-1] != n - clip_len:
                        starts.append(n - clip_len)
                    for st in starts:
                        self.clips.append((s_idx, st, n))

    def __len__(self) -> int:
        return len(self.clips)

    def _augment_clip(self, imgs: List[np.ndarray], masks: List[np.ndarray]):
        if len(imgs) > 1 and random.random() < self.p_reverse:
            imgs = imgs[::-1]
            masks = masks[::-1]

        if len(imgs) > 1 and random.random() < self.p_static:
            pick = random.randrange(len(imgs))
            imgs = [imgs[pick].copy() for _ in range(len(imgs))]
            masks = [masks[pick].copy() for _ in range(len(masks))]

        if random.random() < self.p_hflip:
            imgs = [np.ascontiguousarray(im[:, ::-1]) for im in imgs]
            masks = [np.ascontiguousarray(mk[:, ::-1]) for mk in masks]

        h, w = imgs[0].shape[:2]
        if random.random() < 0.75 and h >= 64 and w >= 64:
            scale = random.uniform(0.45, 1.0)
            ar = random.uniform(0.85, 1.18)
            nh = max(32, min(h, int(h * scale)))
            nw = max(32, min(w, int(w * scale * ar)))
            y0 = random.randint(0, h - nh)
            x0 = random.randint(0, w - nw)
            imgs = [im[y0 : y0 + nh, x0 : x0 + nw] for im in imgs]
            masks = [mk[y0 : y0 + nh, x0 : x0 + nw] for mk in masks]

        sz = (self.img_size, self.img_size)
        imgs = [cv2.resize(im, sz, interpolation=cv2.INTER_LINEAR) for im in imgs]
        masks = [cv2.resize(mk, sz, interpolation=cv2.INTER_NEAREST) for mk in masks]

        if random.random() < 0.40:
            angle = random.uniform(-20.0, 20.0)
            m_rot = cv2.getRotationMatrix2D((self.img_size * 0.5, self.img_size * 0.5), angle, 1.0)
            imgs = [cv2.warpAffine(im, m_rot, sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101) for im in imgs]
            masks = [cv2.warpAffine(mk, m_rot, sz, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for mk in masks]

        if random.random() < 0.70:
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-24.0, 24.0)
            ch_gain = np.array([random.uniform(0.9, 1.1) for _ in range(3)], dtype=np.float32)
            imgs = [np.clip(im.astype(np.float32) * alpha * ch_gain + beta, 0, 255) for im in imgs]
        else:
            imgs = [im.astype(np.float32) for im in imgs]

        if random.random() < 0.15:
            k = random.choice([3, 5])
            imgs = [cv2.GaussianBlur(im, (k, k), 0) for im in imgs]

        return imgs, masks

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s_idx, st, n = self.clips[idx]
        _, frames = self.sequences[s_idx]
        if self.clip_len == 1:
            frame_list = [frames[st]]
        elif n <= self.clip_len:
            idxs = list(range(n)) + [n - 1] * (self.clip_len - n)
            frame_list = [frames[i] for i in idxs]
        else:
            if self.is_train:
                st = max(0, min(n - self.clip_len, st + random.randint(-2, 2)))
            frame_list = frames[st : st + self.clip_len]

        imgs = [_read_rgb(ip) for ip, _, _ in frame_list]
        masks = [_read_mask(gp) for _, gp, _ in frame_list]

        if self.is_train:
            imgs, masks = self._augment_clip(imgs, masks)
        else:
            sz = (self.img_size, self.img_size)
            imgs = [cv2.resize(im, sz, interpolation=cv2.INTER_LINEAR).astype(np.float32) for im in imgs]
            masks = [cv2.resize(mk, sz, interpolation=cv2.INTER_NEAREST) for mk in masks]

        imgs_norm = np.stack([((im / 255.0) - IMAGENET_MEAN) / IMAGENET_STD for im in imgs], axis=0)
        imgs_t = torch.from_numpy(imgs_norm).permute(0, 3, 1, 2).contiguous()
        masks_t = torch.from_numpy(np.stack(masks, axis=0)).unsqueeze(1).contiguous()
        return {"images": imgs_t, "masks": masks_t}
