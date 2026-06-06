#!/usr/bin/env bash
set -euo pipefail
PS4='+ $LINENO: '  # 调试输出显示行号
DATASET_DIR=/mnt/iag/yuanweizhong/datasets/pvb_delivery_11v_86125_uniscene/2026_03_07_14_11_11_dlp_pilotGtParser/2026_03_07_14_11_11_dlp_pilotGtParser_unknown_1772863892910819000_1772863912910819000
CODE_ROOT=/mnt/iag/yuanweizhong/code
REFINE_EXTRINSICS=${REFINE_EXTRINSICS:-1} # 1: 优化外参，0: 不优化外参
REPROCESS=${REPROCESS:-1} # 1: 重新生成含 fov195 的 3dgs_format

export REFINE_EXTRINSICS
# 1 相机 + 5 帧，30 iter，depth loss 从 step 0 开始
export MAX_ITERATIONS=${MAX_ITERATIONS:-110000}
export STREET_GAUSSIANS_MAX_ITERATIONS=$MAX_ITERATIONS
# if [ "$REPROCESS" = "1" ]; then
#     bash -x "$CODE_ROOT/gsr/script/data_process_dlp_pilot.sh" "$DATASET_DIR"
# fi

bash -x "$CODE_ROOT/gsr/script/reconstruct_3dgs.sh" "$DATASET_DIR" 0