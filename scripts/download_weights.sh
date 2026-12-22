#!/usr/bin/env bash
set -euo pipefail

WEIGHTS_DIR="${1:-./weights}"
mkdir -p "${WEIGHTS_DIR}"

echo "=== [1/2] Downloading Official Meta SAM 2.1 Base Checkpoints ==="
SAM21_BASE_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824"

for FNAME in "sam2.1_hiera_large.pt" "sam2.1_hiera_base_plus.pt"; do
  if [ ! -f "${WEIGHTS_DIR}/${FNAME}" ]; then
    echo "Downloading ${FNAME} ..."
    curl -L "${SAM21_BASE_URL}/${FNAME}" -o "${WEIGHTS_DIR}/${FNAME}"
  else
    echo "Found existing ${WEIGHTS_DIR}/${FNAME}, skipping."
  fi
done

echo "=== [2/2] Downloading Pretrained RGSF-Net++ Adapter/Decoder Checkpoints (~38.7 MB each) ==="
GH_RELEASE_BASE="https://github.com/rendaweiSIMIT/RGSF-Net/releases/download/v1.0.0"

download_rgsf_ckpt() {
  local fname="$1"
  local gdrive_id="$2"
  local dst="${WEIGHTS_DIR}/${fname}"

  if [ -f "${dst}" ]; then
    echo "Found existing ${dst}, skipping."
    return 0
  fi

  echo "Attempting download of ${fname} from GitHub Releases (v1.0.0) ..."
  if curl -fsSL "${GH_RELEASE_BASE}/${fname}" -o "${dst}"; then
    echo "Downloaded ${fname} from GitHub Releases."
    return 0
  fi
  rm -f "${dst}"

  echo "Falling back to Google Drive (gdown ID: ${gdrive_id}) ..."
  python3 -m gdown --id "${gdrive_id}" -O "${dst}"
}

download_rgsf_ckpt "rgsf_net_pp_stage1_cod_sam21l_512.pt" "1kDkHRa-yPGwaSudTdSHi6G58bMo3IMh8"
download_rgsf_ckpt "rgsf_net_pp_camotion_sam21l_512.pt"   "1NcOlbYLA7PBM3k8R4KpN6FksY5WB8fsD"
download_rgsf_ckpt "rgsf_net_pp_moca_sam21l_512.pt"       "12OnegS-5asw0Bt5CAU6oO6ZtB9V47qrz"
download_rgsf_ckpt "rgsf_net_pp_yuv20k_sam21l_512.pt"     "1v2oyP1OdiznECjOHu-wHKFTprVa0uof5"

echo "=== All checkpoints are ready in ${WEIGHTS_DIR} ==="
ls -lh "${WEIGHTS_DIR}"
