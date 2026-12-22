#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-./data}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:-./weights}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"

# ==============================================================================
# Stage 1: Static Camouflage Pretraining on COD10K-Train + CAMO-Train (4,040 pairs)
# ==============================================================================
python3 train.py \
  --exp_name stage1_cod_sam21l_512_rgsfpp \
  --dataset cod_train \
  --eval_dataset moca \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --backbone sam2.1_l \
  --adapter_type msta \
  --adapter_rank 48 \
  --motion_type mrga_v2 \
  --decoder_type whbd_idwt \
  --mid_channels 96 \
  --img_size 512 \
  --clip_len 1 \
  --epochs 15 \
  --warmup_epochs 1 \
  --batch_size 16 \
  --lr 3e-4 \
  --gamma_edge 0.5 \
  --gamma_ual 0.2 \
  --gamma_temp 0.0 \
  --ema 0.995 \
  --eval_every 5

STAGE1_CKPT="${OUTPUT_ROOT}/stage1_cod_sam21l_512_rgsfpp/checkpoints/best.pt"

# ==============================================================================
# Stage 2A: Anti-Forgetting Video Fine-Tuning on CAMotion
# ==============================================================================
python3 train.py \
  --exp_name cam_2stage_rgsfpp_sam21l_512 \
  --dataset camotion \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --init_from "${STAGE1_CKPT}" \
  --backbone sam2.1_l \
  --adapter_type msta \
  --adapter_rank 48 \
  --motion_type mrga_v2 \
  --decoder_type whbd_idwt \
  --mid_channels 96 \
  --img_size 512 \
  --clip_len 5 \
  --clip_stride 3 \
  --epochs 8 \
  --warmup_epochs 1 \
  --batch_size 4 \
  --lr 2e-4 \
  --spatial_lr_scale 0.15 \
  --gamma_edge 0.5 \
  --gamma_ual 0.2 \
  --gamma_temp 0.3 \
  --ema 0.995 \
  --eval_every 2

# ==============================================================================
# Stage 2B: Anti-Forgetting Video Fine-Tuning on MoCA-Mask
# ==============================================================================
python3 train.py \
  --exp_name moca_2stage_rgsfpp_sam21l_512 \
  --dataset moca \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --init_from "${STAGE1_CKPT}" \
  --backbone sam2.1_l \
  --adapter_type msta \
  --adapter_rank 48 \
  --motion_type mrga_v2 \
  --decoder_type whbd_idwt \
  --mid_channels 96 \
  --img_size 512 \
  --clip_len 5 \
  --clip_stride 3 \
  --epochs 12 \
  --warmup_epochs 1 \
  --batch_size 4 \
  --lr 2e-4 \
  --spatial_lr_scale 0.05 \
  --gamma_edge 0.5 \
  --gamma_ual 0.2 \
  --gamma_temp 0.3 \
  --ema 0.995 \
  --eval_every 3

# ==============================================================================
# Stage 2C: Anti-Forgetting Video Fine-Tuning on YUV20K
# ==============================================================================
python3 train.py \
  --exp_name yuv_2stage_rgsfpp_sam21l_512 \
  --dataset yuv20k \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --init_from "${STAGE1_CKPT}" \
  --backbone sam2.1_l \
  --adapter_type msta \
  --adapter_rank 48 \
  --motion_type mrga_v2 \
  --decoder_type whbd_idwt \
  --mid_channels 96 \
  --img_size 512 \
  --clip_len 5 \
  --clip_stride 3 \
  --epochs 10 \
  --warmup_epochs 1 \
  --batch_size 4 \
  --lr 2e-4 \
  --spatial_lr_scale 0.10 \
  --gamma_edge 0.5 \
  --gamma_ual 0.2 \
  --gamma_temp 0.3 \
  --ema 0.995 \
  --eval_every 2
