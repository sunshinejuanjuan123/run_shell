#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_ROOT="$SCRIPT_DIR"
WORKSPACE_ROOT=$(realpath "${CODE_ROOT}/..")

DEST="${DEST:-$WORKSPACE_ROOT/datasets}"
DELIVERY_JSON="${DELIVERY_JSON:-$DEST/pvb_delivery_11v_86124.json}"
INDEX="${INDEX:-0}"
AOSS_CONFIG="${AOSS_CONFIG:-$CODE_ROOT/scenextoolkit/scenextoolkit/config/aoss.conf}"
RESOLVE_PY="$CODE_ROOT/scenextoolkit/resolve_pvb_root_paths.py"
PIPELINE_LOG="$CODE_ROOT/scenextoolkit/run_pvb_pipeline.sh.out"

DELIVERY_JSON="$DELIVERY_JSON" \
  DEST="$DEST" \
  INDEX="$INDEX" \
  bash -x "$CODE_ROOT/scenextoolkit/run_pvb_pipeline.sh" 2>&1 | tee "$PIPELINE_LOG"

# 与 run_pvb_pipeline.sh 内部相同：从 delivery 解析场景目录（ROOT_PATH）
mapfile -t ROOT_PATHS < <(python3 "$RESOLVE_PY" "$DELIVERY_JSON" "$INDEX" "$DEST" "$AOSS_CONFIG")
if [[ "${#ROOT_PATHS[@]}" -eq 0 ]]; then
  echo "错误: 未能解析场景目录，请检查 $PIPELINE_LOG" >&2
  exit 1
fi
DATASET_DIR="${ROOT_PATHS[0]}"
echo "DATASET_DIR: $DATASET_DIR"

bash -x "$CODE_ROOT/gsr/script/reconstruct.sh" "$DATASET_DIR" zhiji
bash -x "$CODE_ROOT/gsr/script/reconstruct_3dgs.sh" "$DATASET_DIR" 0
