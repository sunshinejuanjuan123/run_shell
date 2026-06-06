#!/usr/bin/env bash
# LiDAR depth supervision training launcher
set -euo pipefail

DATASET_DIR=/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene/2026_03_07_14_11_11_dlp_pilotGtParser/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000
CODE_ROOT=/mnt/iag/yuanweizhong/code
GS_DATA_ROOT="${DATASET_DIR}/3dgs_format"

source /mnt/iag/yuanweizhong/miniconda3/etc/profile.d/conda.sh
conda activate gs-reconstruction

cd "${CODE_ROOT}/street_gaussians_ns"
pip install -e . --no-deps -q

# Generate LiDAR depth maps if missing
if [ ! -d "${GS_DATA_ROOT}/depths" ] || [ -z "$(find "${GS_DATA_ROOT}/depths" -name '*.npz' 2>/dev/null | head -1)" ]; then
    echo "[depth] Generating LiDAR depth maps..."
    python scripts/pythons/generate_lidar_depth.py \
        --data_root "$DATASET_DIR" \
        --gs_data_root "$GS_DATA_ROOT"
fi

cd "$CODE_ROOT"
export SKIP_SEGS=1
export REPROCESS=${REPROCESS:-0}
bash -x run_pvb_delivery_11v_86125_uniscene.sh
