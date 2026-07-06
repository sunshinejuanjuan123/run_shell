#!/usr/bin/env bash

set -euo pipefail
PS4='+ $LINENO: '  # 调试输出显示行号
source /mnt/iag/yuanweizhong/miniconda3/bin/activate /mnt/iag/yuanweizhong/miniconda3/envs/gs-reconstruction
# dataset_dir=/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene/2026_03_07_14_11_11_dlp_pilotGtParser/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000_nodepth_mask_refine/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000

# dataset_dir=/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene/2026_03_07_14_11_11_dlp_pilotGtParser/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000
dataset_dir=/mnt/iag/yuanweizhong/datasets/t3_data/
# dataset_dir=

DATASET_DIR=${DATASET_DIR:-${dataset_dir}}
if [ "$#" -ge 1 ] && [ -n "${1:-}" ]; then
    DATASET_DIR=$1
fi
DATASET_DIR=$(realpath "$DATASET_DIR")
CODE_ROOT=/mnt/iag/yuanweizhong/code
REFINE_EXTRINSICS=${REFINE_EXTRINSICS:-1}
REPROCESS=${REPROCESS:-1}

# # L29 私有格式 -> t3 uniscene 布局（REPROCESS=1 或缺少 unisceneproto 时自动转换）
# if [ -d "${DATASET_DIR}/outputs/add_annotations_DF_0520" ]; then
#     if [ "$REPROCESS" = "1" ] || [ ! -f "${DATASET_DIR}/plannerGt/unisceneproto.json" ]; then
#         echo "[L29] 转换私有 DF 格式为 t3 uniscene 布局: ${DATASET_DIR}"
#         PYTHONPATH="${CODE_ROOT}/scenextoolkit:${PYTHONPATH:-}" \
#             python "${CODE_ROOT}/gsr/script/convert_l29_to_t3.py" \
#             --l29-dir "$DATASET_DIR"
#     fi
# fi

export REFINE_EXTRINSICS
export GS_DATA_DIR_NAME=${GS_DATA_DIR_NAME:-3dgs_format_v1}
export POINT_CLOUD_MODE=${POINT_CLOUD_MODE:-lidar}
export SKIP_SFM=${SKIP_SFM:-0}
export DENSE_CAMERA_IDS=${DENSE_CAMERA_IDS:-${TRAIN_CAMERA_IDS:-"1 2 3 4 5 6 7 8 9 10 11"}}
export DENSE_MAX_IMAGE_SIZE=${DENSE_MAX_IMAGE_SIZE:-1200}
export DENSE_GPU_INDEX=${DENSE_GPU_INDEX:-0}
export DENSE_CACHE_SIZE=${DENSE_CACHE_SIZE:-16}
export DENSE_VOXEL_SIZE=${DENSE_VOXEL_SIZE:-0.05}
export DENSE_MAX_POINTS=${DENSE_MAX_POINTS:-0}
# 未显式设置时由 train.sh 按图像数量自动选择（>2000 张 -> 4，>500 -> 2）
export TRAIN_DOWNSCALE_FACTOR=${TRAIN_DOWNSCALE_FACTOR:-}
export SKIP_SEGS=${SKIP_SEGS:-0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export STEPS_PER_EVAL_BATCH=${STEPS_PER_EVAL_BATCH:-2000}
export STEPS_PER_EVAL_IMAGE=${STEPS_PER_EVAL_IMAGE:-2000}
export RESUME_LATEST_CKPT=${RESUME_LATEST_CKPT:-0}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-v1}
# 监督相机按 colmap/sparse/0/cameras.bin 的 camera_id 传入:
#   1-7=pinhole, 8=front fisheye, 9=rear, 10=right, 11=left (fov200/fov195)
TRAIN_CAMERA_IDS=${TRAIN_CAMERA_IDS:-"1 2 3 4 5 6 7 8 9 10 11"}
read -r -a train_camera_ids <<< "$TRAIN_CAMERA_IDS"
export MAX_ITERATIONS=${MAX_ITERATIONS:-70000}
# export STREET_GAUSSIANS_MAX_ITERATIONS=$MAX_ITERATIONS
# # 可选:
# #   GS_DATA_DIR_NAME=3dgs_format_v1 bash run_pvb_delivery_11v_86125_uniscene.sh /path/to/scene
# #   GS_DATA_ROOT=/path/to/scene/3dgs_format_v1 bash run_pvb_delivery_11v_86125_uniscene.sh /path/to/scene
# if [ "$REPROCESS" = "1" ]; then
#     bash -x "$CODE_ROOT/gsr/script/data_process_dlp_pilot.sh" "$DATASET_DIR"
# fi

# bash -x "$CODE_ROOT/gsr/script/reconstruct_3dgs.sh" "$DATASET_DIR" 0 "${train_camera_ids[@]}"
SKIP_EXPORT=1 SKIP_TRAIN=1 bash -x "$CODE_ROOT/gsr/script/reconstruct_3dgs.sh" "$DATASET_DIR" 0
