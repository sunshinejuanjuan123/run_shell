#!/usr/bin/env bash
# 冒烟测试：单相机 + 少量帧 + 少量迭代，校验 train + eval 流程
set -euo pipefail
PS4='+ $LINENO: '

# DATASET_DIR=/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene/2026_03_07_14_11_11_dlp_pilotGtParser/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000
# DATASET_DIR=/mnt/iag/chenjianguo/t3_data/
DATASET_DIR=/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene/2026_03_07_14_11_11_dlp_pilotGtParser/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000_nodepth_mask_refine/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000
CODE_ROOT=/mnt/iag/yuanweizhong/code

export REFINE_EXTRINSICS=${REFINE_EXTRINSICS:-1}
export SKIP_SEGS=1
export SKIP_RENDER=1
export SKIP_EXPORT=1
export SAVE_EVAL_IMAGES=1

# 1 个相机(center_camera_fov30)，10 帧(保证有 eval 集)，训练 10 iter(触发 eval)
export MAX_ITERATIONS=${MAX_ITERATIONS:-10000}
export FRAME_SELECT=${FRAME_SELECT:-"1151 1171"}
export STREET_GAUSSIANS_MAX_ITERATIONS=$MAX_ITERATIONS
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-smoke}

echo "[smoke] camera=center_camera_fov30 (camera_id=1), frame_select=${FRAME_SELECT}, max_iterations=${MAX_ITERATIONS}, experiment=${EXPERIMENT_NAME}"
echo "[smoke] eval triggers at step 3/6/9 (batch+image), step 9 (all images)"
echo "[smoke] eval PNGs -> <run_dir>/eval_images/step_XXXXXX/"

bash -x "$CODE_ROOT/gsr/script/reconstruct_3dgs.sh" "$DATASET_DIR" 0