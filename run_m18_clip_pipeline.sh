#!/usr/bin/env bash
# End-to-end: clip DF -> dlp_pilot format -> 3DGS pipeline
set -euo pipefail
PS4='+ $LINENO: '

CLIP_DIR=${CLIP_DIR:-/mnt/iag/yuanweizhong/datasets/clip_M18-2_07_20251223101256_DF}
ZIP_PATH=${ZIP_PATH:-/mnt/iag/yuanweizhong/datasets/clip_M18-2_07_20251223101256_DF.zip}
CODE_ROOT=/mnt/iag/yuanweizhong/code
LOG=${LOG:-/mnt/iag/yuanweizhong/datasets/m18_clip_pipeline.log}

exec > >(tee -a "$LOG") 2>&1

echo "========== $(date) M18 clip pipeline start =========="

# if [[ -f "$ZIP_PATH" ]]; then
#   echo "[1/4] zip integrity check"
#   bash /mnt/iag/yuanweizhong/check_zip.sh "$ZIP_PATH"
# fi

# echo "[2/4] convert clip DF -> dlp_pilotGtParser"
# export ZIP_PATH
# bash "$CODE_ROOT/gsr/script/convert_clip_df_to_dlp_pilot.sh" "$CLIP_DIR"

SCENE_DIR=$(python3 - <<'PY'
import json, glob
root="/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene"
paths=sorted(glob.glob(root+"/M18_2_07_*_dlp_pilotGtParser_only_rgb/M18_2_07_*_dlp_pilotGtParser_unknown_*"))
if not paths:
    raise SystemExit("converted scene not found")
print(paths[-1])
PY
)

echo "[3/4] run 3DGS pipeline on $SCENE_DIR"
export SKIP_EGO_MASK=${SKIP_EGO_MASK:-0}
export REFINE_EXTRINSICS=${REFINE_EXTRINSICS:-1}
export REPROCESS=${REPROCESS:-1}
export SKIP_SFM=${SKIP_SFM:-0}
export MAX_ITERATIONS=${MAX_ITERATIONS:-70000}
export STREET_GAUSSIANS_MAX_ITERATIONS=$MAX_ITERATIONS
export POINT_CLOUD_MODE=${POINT_CLOUD_MODE:-dense}
export TRAIN_CAMERA_IDS=${TRAIN_CAMERA_IDS:-"1 2 3 4 5 6 7"}
export DENSE_CAMERA_IDS=${DENSE_CAMERA_IDS:-$TRAIN_CAMERA_IDS}
export DENSE_MAX_IMAGE_SIZE=${DENSE_MAX_IMAGE_SIZE:-1200}
export DENSE_GPU_INDEX=${DENSE_GPU_INDEX:-0}
export DENSE_CACHE_SIZE=${DENSE_CACHE_SIZE:-16}
export DENSE_VOXEL_SIZE=${DENSE_VOXEL_SIZE:-0.05}
export DENSE_MAX_POINTS=${DENSE_MAX_POINTS:-0}
export TRAIN_DOWNSCALE_FACTOR=${TRAIN_DOWNSCALE_FACTOR:-2}
export FRAME_SELECT=${FRAME_SELECT:-}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-v1}
export SKIP_TRAIN=${SKIP_TRAIN:-0}
export SKIP_RENDER=${SKIP_RENDER:-0}
export SKIP_EXPORT=${SKIP_EXPORT:-1}
export SKIP_SEGS=${SKIP_SEGS:-0}
export LIDAR_NAMES=${LIDAR_NAMES:-top_center_lidar}

cd "$CODE_ROOT"
bash -x run_pvb_delivery_11v_86125_uniscene.sh "$SCENE_DIR"

echo "[4/4] verify outputs"
test -f "$SCENE_DIR/plannerGt/unisceneproto.json"
test -d "$SCENE_DIR/3dgs_format/images"
test -d "$SCENE_DIR/3dgs_format/colmap"
if [[ "${POINT_CLOUD_MODE}" == "dense" ]]; then
    test -f "$SCENE_DIR/3dgs_format/colmap/dense/fused.ply"
    test -f "$SCENE_DIR/3dgs_format/colmap/sparse/0/points3D.bin"
fi

echo "========== $(date) M18 clip pipeline done =========="
echo "Scene: $SCENE_DIR"
echo "Log: $LOG"
