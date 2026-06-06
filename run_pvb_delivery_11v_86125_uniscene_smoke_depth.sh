#!/usr/bin/env bash
# 冒烟测试：验证 LiDAR depth 监督（depth_loss + tensorboard metrics）
set -euo pipefail
PS4='+ $LINENO: '

DATASET_DIR=/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene/2026_03_07_14_11_11_dlp_pilotGtParser/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000
CODE_ROOT=/mnt/iag/yuanweizhong/code
GS_DATA_ROOT="${DATASET_DIR}/3dgs_format"

export REFINE_EXTRINSICS=${REFINE_EXTRINSICS:-1}
export SKIP_SEGS=1
export SKIP_RENDER=1
export SKIP_EXPORT=1
export REPROCESS=0

# 1 相机 + 5 帧，30 iter，depth loss 从 step 0 开始
export MAX_ITERATIONS=${MAX_ITERATIONS:-30}
export FRAME_SELECT=${FRAME_SELECT:-"0 5"}
export STREET_GAUSSIANS_MAX_ITERATIONS=$MAX_ITERATIONS
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-smoke_depth}
export DEPTH_LOSS_START_STEP=${DEPTH_LOSS_START_STEP:-0}
export DEPTH_LOSS_MULT=${DEPTH_LOSS_MULT:-0.05}

echo "[smoke_depth] camera_id=1, frame_select=${FRAME_SELECT}, max_iterations=${MAX_ITERATIONS}"
echo "[smoke_depth] depth_loss_start_step=${DEPTH_LOSS_START_STEP}, depth_loss_mult=${DEPTH_LOSS_MULT}"
echo "[smoke_depth] expect depth_loss / depth_l1 in train logs and tensorboard"

source /mnt/iag/yuanweizhong/miniconda3/etc/profile.d/conda.sh
conda activate gs-reconstruction
cd "${CODE_ROOT}/street_gaussians_ns"
pip install -e . --no-deps -q

# 确保 depth 图存在
if [ ! -d "${GS_DATA_ROOT}/depths" ] || [ -z "$(find "${GS_DATA_ROOT}/depths" -name '*.npz' 2>/dev/null | head -1)" ]; then
    echo "[smoke_depth] generating LiDAR depth maps..."
    python scripts/pythons/generate_lidar_depth.py \
        --data_root "$DATASET_DIR" \
        --gs_data_root "$GS_DATA_ROOT"
fi

bash -x "$CODE_ROOT/gsr/script/reconstruct_3dgs.sh" "$DATASET_DIR" 0 1

# 校验 depth_loss 是否出现在日志/events
RUN_DIR=$(ls -d "${GS_DATA_ROOT}/${EXPERIMENT_NAME}/street-gaussians-ns"/*/ 2>/dev/null | sort -r | head -1)
echo "[smoke_depth] run_dir=${RUN_DIR}"

if [ -d "${RUN_DIR}" ]; then
    EVENTS=$(find "${RUN_DIR}" -name 'events.out.tfevents.*' 2>/dev/null | head -1)
    if [ -n "${EVENTS}" ]; then
        python - <<PY
from tensorboard.backend.event_processing import event_accumulator
import sys
ea = event_accumulator.EventAccumulator("${EVENTS}", size_guidance={"scalars": 0})
ea.Reload()
tags = ea.Tags().get("scalars", [])
depth_tags = [t for t in tags if "depth" in t.lower()]
print("tensorboard depth-related scalars:", depth_tags)
if not depth_tags:
    print("WARN: no depth scalars in tensorboard")
    sys.exit(1)
PY
        echo "[smoke_depth] PASS: depth metrics found in tensorboard"
    else
        echo "[smoke_depth] WARN: no tensorboard events yet"
    fi
fi
