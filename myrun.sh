#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR=/mnt/iag/yuanweizhong/datasets/2026_03_06_11_07_32_dlp_pilotGtParser/2026_03_06_11_07_32_dlp_pilotGtParser_unknown_1772766473210033000_1772766493210033000
CODE_ROOT=/mnt/iag/yuanweizhong/code

bash -x "$CODE_ROOT/gsr/script/reconstruct.sh" "$DATASET_DIR" zhiji
bash -x "$CODE_ROOT/gsr/script/reconstruct_3dgs.sh" "$DATASET_DIR" 0