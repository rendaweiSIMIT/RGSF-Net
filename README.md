# RGSF-Net++: Reliability-Gated Spatio-Temporal Adaptation and Orthogonal Wavelet Boundary Decoding for Video Camouflaged Object Detection

Official PyTorch implementation for reproducing all training, evaluation, cross-domain zero-shot generalization, and training-free **Reliability-Guided Memory Propagation (RG-MP)** experiments of **RGSF-Net++** across **CAMotion**, **MoCA-Mask**, **CAD**, and **YUV20K**.

---

## 1. Highlights

- **Parameter-Efficient Spatio-Temporal Foundation Adaptation**: Freezes >95% of the SAM 2.1 Hiera backbone and trains only **10.05M** parameters (`4.53%` of `222.20M` total parameters, yielding compact **38.7 MB** checkpoints) at **58.25 FPS** (BF16 on NVIDIA A100).
- **Core Architecture**:
  - **Multi-Scale Spatio-Temporal Adapter (MSTA)**: Zero-initialized dual-dilation 3D depthwise bottleneck adapters (`d_t = 1, 2`) injected before frozen Hiera blocks.
  - **Motion-Reliability Gated Aggregation (MRGA-v2)**: Joint first-order velocity and second-order acceleration feature residuals modulated by channel-spatial reliability gates and coarse cross-frame self-attention to suppress dynamic background clutter (*Motion-Noise Paradox*).
  - **Orthogonal Wavelet High-Frequency Boundary Decoder (WHBD-IDWT)**: Exact zero-parameter 2D Haar DWT/IDWT subband reconstruction guided by coarse boundary uncertainty `U = 4P(1 - P)`.
  - **Training-Free Reliability-Guided Memory Propagation (RG-MP)**: Reuses the exact same frozen `sam2.1_hiera_large.pt` checkpoint (zero extra parameters, zero optical flow or VLM models, zero human/GT prompts) by selecting high-reliability pivotal anchor frames via `WHBD` pixel uncertainty and temporal consensus for bidirectional 1024px memory propagation.

---

## 2. Benchmark Results Summary

| Benchmark | Setting | $S_\alpha \uparrow$ | $F_\beta^w \uparrow$ | $E_\phi^m \uparrow$ | $\text{MAE} \downarrow$ | $\text{mDice} \uparrow$ | $\text{mIoU} \uparrow$ | $\text{dtSSD} \downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CAMotion** (115 vids / 6,775 frames) | End-to-End (`RGSF-Net++`) | 0.8541 | 0.7316 | 0.9081 | 0.0204 | 0.7671 | 0.6706 | 0.0867 |
| **CAMotion** (115 vids / 6,775 frames) | `+ RG-MP` (Pure / Fused) | **0.8723 / 0.8742** | **0.7855** | **0.9225** | **0.0165** | **0.8040** | **0.7195** | **0.0758 / 0.0751** |
| **MoCA-Mask** (16 vids / 745 frames) | End-to-End (`RGSF-Net++`) | 0.7481 | 0.4926 | 0.8400 | 0.0078 | 0.5314 | 0.4466 | 0.0584 |
| **MoCA-Mask** (16 vids / 745 frames) | `+ RG-MP` (Pure / Fused) | **0.8141 / 0.8176** | **0.6559** | **0.8853** | **0.0055** | **0.6797** | **0.5788** | **0.0502 / 0.0488** |
| **CAD** (9 vids / 191 GT frames) | Zero-Shot End-to-End (`CAM -> CAD`) | 0.8385 | 0.6485 | 0.9119 | 0.0166 | 0.6773 | 0.6015 | 0.1165 |
| **CAD** (9 vids / 191 GT frames) | Zero-Shot `+ RG-MP` (Pure / Fused) | **0.8392 / 0.8464** | **0.6755** | **0.9326** | **0.0128** | **0.6844** | **0.6226** | **0.1006** |
| **YUV20K** (25 vids / 1,257 frames) | `+ RG-MP` (Fused) | **0.8902** | **0.8008** | **0.9328** | **0.0299** | **0.8214** | **0.7607** | **0.0738** |

---

## 3. Environment Installation

Requires Python 3.10+ and PyTorch 2.3+ with CUDA (BF16 Tensor Core GPU recommended, e.g., NVIDIA RTX 3090/4090 or A100).

```bash
git clone git@github.com:rendaweiSIMIT/RGSF-Net.git
cd RGSF-Net

# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Install official Meta SAM 2 repository (used for frozen Hiera trunk & SAM2VideoPredictor)
mkdir -p third_party
git clone https://github.com/facebookresearch/sam2.git third_party/sam2
pip install -e third_party/sam2 --no-build-isolation
```

---

## 4. Pretrained Weights Download & Usage

Because `RGSF-Net++` keeps the SAM 2.1 Hiera trunk frozen, each checkpoint stores **only the trainable adapter/decoder parameters and BatchNorm buffers (~38.7 MB per `.pt` file)** and pairs at runtime with Meta's official `sam2.1_hiera_large.pt` checkpoint.

### Option A: One-Click Automated Download Script

```bash
bash scripts/download_weights.sh ./weights
```

This script downloads both Meta's official `sam2.1_hiera_large.pt` / `sam2.1_hiera_base_plus.pt` and all four pretrained `RGSF-Net++` checkpoints into `./weights/` (automatically trying GitHub Releases `v1.0.0` first and falling back to Google Drive via `gdown`).

### Option B: Manual Download Links & SHA-256 Checksums

1. **Official SAM 2.1 Base Weights** (place into `./weights/`):
   - [`sam2.1_hiera_large.pt`](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt)
   - [`sam2.1_hiera_base_plus.pt`](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt)
2. **Pretrained `RGSF-Net++` Checkpoints** (place into `./weights/`):
   - **GitHub Releases (`v1.0.0`)**: <https://github.com/rendaweiSIMIT/RGSF-Net/releases/tag/v1.0.0>
   - **Google Drive Folder**: <https://drive.google.com/drive/folders/14J-TkFXd1kyDXuttuPs0Q-B6anrDBDhi>

| Checkpoint Filename | Training Stage / Dataset | Size | Google Drive File ID (`gdown --id`) | SHA-256 (first 16 hex) |
| :--- | :--- | :---: | :--- | :--- |
| `rgsf_net_pp_stage1_cod_sam21l_512.pt` | Stage-1 Static (`COD10K + CAMO`, 4,040 imgs) | 38.69 MB | `1kDkHRa-yPGwaSudTdSHi6G58bMo3IMh8` | `8907c97a2a4c4dfc` |
| `rgsf_net_pp_camotion_sam21l_512.pt` | Stage-2 Video (`CAMotion`, also used for `CAD` zero-shot) | 38.73 MB | `1NcOlbYLA7PBM3k8R4KpN6FksY5WB8fsD` | `9836ff0ea062ae4e` |
| `rgsf_net_pp_moca_sam21l_512.pt` | Stage-2 Video (`MoCA-Mask`) | 38.69 MB | `12OnegS-5asw0Bt5CAU6oO6ZtB9V47qrz` | `2bf65b5e2e4e32aa` |
| `rgsf_net_pp_yuv20k_sam21l_512.pt` | Stage-2 Video (`YUV20K`) | 38.70 MB | `1v2oyP1OdiznECjOHu-wHKFTprVa0uof5` | `fd149b21d1643210` |

Manual `gdown` example:
```bash
mkdir -p weights
gdown --id 1kDkHRa-yPGwaSudTdSHi6G58bMo3IMh8 -O weights/rgsf_net_pp_stage1_cod_sam21l_512.pt
gdown --id 1NcOlbYLA7PBM3k8R4KpN6FksY5WB8fsD -O weights/rgsf_net_pp_camotion_sam21l_512.pt
gdown --id 12OnegS-5asw0Bt5CAU6oO6ZtB9V47qrz -O weights/rgsf_net_pp_moca_sam21l_512.pt
gdown --id 1v2oyP1OdiznECjOHu-wHKFTprVa0uof5 -O weights/rgsf_net_pp_yuv20k_sam21l_512.pt
```

---

## 5. Dataset Preparation

Organize the datasets under `./data` (or pass `--data_root /your/path` or export `RGSF_DATA_ROOT=/your/path`):

```text
data/
├── COD_Train/                      # Stage-1 static pretraining (COD10K-Train 3,040 + CAMO-Train 1,000 = 4,040 pairs)
│   └── TrainValDataset/
│       ├── Imgs/
│       └── GT/
├── CAMotion/                       # Yao et al. (IJCV 2026)
│   ├── TrainDataset_per_sq/<seq>/{Imgs,GT}/
│   ├── TestDataset_per_sq/<seq>/{Imgs,GT}/
│   └── attributes_per_sequence.txt
├── MoCA-Mask/                      # Cheng et al. (CVPR 2022)
│   ├── TrainDataset_per_sq/<seq>/{Imgs,GT}/
│   └── TestDataset_per_sq/<seq>/{Imgs,GT}/
├── YUV20K/                         # Liu et al. (2026)
│   ├── <seq>/{Imgs,GT}/
│   ├── train_list.txt
│   └── test_list.txt
└── CAD/                            # Bideau & Learned-Miller (ECCV 2016)
    └── CamouflagedAnimalDataset/
        ├── original_data/<seq>/frames/
        └── converted_mask/<seq>/groundtruth/
```

---

## 6. Inference & Quantitative Evaluation

Run all 4 benchmarks (both End-to-End and Training-Free `RG-MP`) with a single script:

```bash
bash scripts/eval_all.sh
```

Or evaluate an individual benchmark directly:

### (A) End-to-End Single-Pass Inference (`evaluate.py`)

```bash
# CAMotion test set (+ attribute breakdown & fvcore GFLOPs/FPS audit)
python3 evaluate.py \
  --ckpt ./weights/rgsf_net_pp_camotion_sam21l_512.pt \
  --dataset camotion \
  --data_root ./data \
  --weights_root ./weights \
  --pred_dir ./outputs/preds_camotion_e2e \
  --out_json ./outputs/results/eval_camotion_e2e.json \
  --measure_efficiency

# MoCA-Mask test set
python3 evaluate.py \
  --ckpt ./weights/rgsf_net_pp_moca_sam21l_512.pt \
  --dataset moca \
  --data_root ./data \
  --weights_root ./weights \
  --pred_dir ./outputs/preds_moca_e2e \
  --out_json ./outputs/results/eval_moca_e2e.json

# CAD zero-shot evaluation
python3 evaluate.py \
  --ckpt ./weights/rgsf_net_pp_camotion_sam21l_512.pt \
  --dataset cad \
  --data_root ./data \
  --weights_root ./weights \
  --pred_dir ./outputs/preds_cad_zs_e2e \
  --out_json ./outputs/results/eval_cad_zs_e2e.json
```

### (B) Training-Free Reliability-Guided Memory Propagation (`rgmp_eval.py`)

```bash
# MoCA-Mask + RG-MP (achieves S_alpha = 0.8176 fused / 0.8141 pure, mIoU = 0.5788)
python3 rgmp_eval.py \
  --ckpt ./weights/rgsf_net_pp_moca_sam21l_512.pt \
  --dataset moca \
  --data_root ./data \
  --weights_root ./weights \
  --output_root ./outputs \
  --tag rgmp_moca_k3 \
  --top_k 3 --alpha 0.70

# CAMotion + RG-MP (achieves S_alpha = 0.8742 fused / 0.8723 pure, mIoU = 0.7195)
python3 rgmp_eval.py \
  --ckpt ./weights/rgsf_net_pp_camotion_sam21l_512.pt \
  --dataset camotion \
  --data_root ./data \
  --weights_root ./weights \
  --output_root ./outputs \
  --tag rgmp_camotion_k3 \
  --top_k 3 --alpha 0.65
```

### (C) Interpretability Heatmap Visualization (`visualize.py`)

```bash
python3 visualize.py \
  --ckpt ./weights/rgsf_net_pp_camotion_sam21l_512.pt \
  --dataset camotion \
  --data_root ./data \
  --weights_root ./weights \
  --seq African_twig_mantis_3 \
  --start_idx 10 \
  --out ./outputs/figures/mechanism_mantis.png
```

---

## 7. Reproducing Two-Stage Training from Scratch

To reproduce Stage-1 static camouflage pretraining (`COD10K + CAMO`) followed by Stage-2 anti-forgetting differential-LR video fine-tuning (`--spatial_lr_scale`):

```bash
bash scripts/train_2stage.sh
```

To run systematic architectural ablations (e.g., static adapter, single-dilation `msta_d1`, ungated `diff_add`, first-order `mrga_d1`, `whbd_no_u`, or clip lengths `T = 1, 3, 5, 7`), configure `--adapter_type`, `--motion_type`, `--decoder_type`, and `--clip_len` via `train.py --help`.

---

## 8. Repository Structure

```text
RGSF-Net/
├── models/
│   ├── __init__.py
│   ├── rgsf_net.py          # MSTA adapters, RFB, MRGA-v2, and orthogonal 2D Haar WHBD-IDWT decoder
│   └── losses.py            # Weighted structure loss, Sobel edge loss, cosine-ramped UAL, temporal loss
├── datasets.py              # Video clip dataloader with consistent spatial-temporal & static-clip augmentations
├── metrics.py               # Official PySODMetrics + temporal dtSSD + CAMotion 8-attribute evaluation
├── train.py                 # Two-stage trainer with anti-forgetting differential LR & TrainableEMA
├── evaluate.py              # Sliding-window end-to-end evaluator & fvcore FLOPs/FPS benchmark
├── rgmp_eval.py             # Training-free Reliability-Guided SAM 2.1 Memory Propagation (RG-MP)
├── visualize.py             # 300-DPI qualitative sequence grids & MRGA/WHBD mechanism heatmaps
├── scripts/
│   ├── download_weights.sh  # Automated downloader for SAM 2.1 & RGSF-Net++ checkpoints
│   ├── train_2stage.sh      # Full Stage-1 & Stage-2 training pipeline
│   └── eval_all.sh          # One-click evaluation across CAMotion, MoCA-Mask, CAD, and YUV20K
├── requirements.txt
└── LICENSE
```

---

## 9. License

This project is released under the [MIT License](LICENSE). SAM 2.1 base weights follow Meta's Apache 2.0 License.
