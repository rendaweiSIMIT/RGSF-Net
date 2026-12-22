#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-./data}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:-./weights}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"

echo "=== [1] End-to-End RGSF-Net++ Evaluation across All 4 Benchmarks ==="

python3 evaluate.py \
  --ckpt "${WEIGHTS_ROOT}/rgsf_net_pp_camotion_sam21l_512.pt" \
  --dataset camotion \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --pred_dir "${OUTPUT_ROOT}/preds_camotion_e2e" \
  --out_json "${OUTPUT_ROOT}/results/eval_camotion_e2e.json" \
  --measure_efficiency

python3 evaluate.py \
  --ckpt "${WEIGHTS_ROOT}/rgsf_net_pp_moca_sam21l_512.pt" \
  --dataset moca \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --pred_dir "${OUTPUT_ROOT}/preds_moca_e2e" \
  --out_json "${OUTPUT_ROOT}/results/eval_moca_e2e.json"

python3 evaluate.py \
  --ckpt "${WEIGHTS_ROOT}/rgsf_net_pp_camotion_sam21l_512.pt" \
  --dataset cad \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --pred_dir "${OUTPUT_ROOT}/preds_cad_zs_e2e" \
  --out_json "${OUTPUT_ROOT}/results/eval_cad_zs_e2e.json"

python3 evaluate.py \
  --ckpt "${WEIGHTS_ROOT}/rgsf_net_pp_yuv20k_sam21l_512.pt" \
  --dataset yuv20k \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --pred_dir "${OUTPUT_ROOT}/preds_yuv20k_e2e" \
  --out_json "${OUTPUT_ROOT}/results/eval_yuv20k_e2e.json"

echo "=== [2] Training-Free RG-MP Evaluation across All 4 Benchmarks ==="

python3 rgmp_eval.py \
  --ckpt "${WEIGHTS_ROOT}/rgsf_net_pp_camotion_sam21l_512.pt" \
  --dataset camotion \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --tag rgmp_camotion_k3 \
  --top_k 3 --alpha 0.65

python3 rgmp_eval.py \
  --ckpt "${WEIGHTS_ROOT}/rgsf_net_pp_moca_sam21l_512.pt" \
  --dataset moca \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --tag rgmp_moca_k3 \
  --top_k 3 --alpha 0.70

python3 rgmp_eval.py \
  --ckpt "${WEIGHTS_ROOT}/rgsf_net_pp_camotion_sam21l_512.pt" \
  --dataset cad \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --tag rgmp_cad_zs_k3 \
  --top_k 3 --alpha 0.70

python3 rgmp_eval.py \
  --ckpt "${WEIGHTS_ROOT}/rgsf_net_pp_yuv20k_sam21l_512.pt" \
  --dataset yuv20k \
  --data_root "${DATA_ROOT}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --tag rgmp_yuv20k_k3 \
  --top_k 3 --alpha 0.70
