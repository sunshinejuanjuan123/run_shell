#!/usr/bin/env bash
# 11v 渲染冒烟：随机选取同一 timestamp 的 11 路相机各 1 帧，共 11 张
#
# 用法:
#   bash run_pvb_delivery_11v_86125_uniscene_render_smoke.sh <dataset_dir> [run_dir]
#
# 参数:
#   dataset_dir  数据集根目录（含 3dgs_format_v1 子目录）
#   run_dir      可选，指定训练输出目录：
#                  - 绝对路径：直接使用（需含 config.yml）
#                  - 相对名：  .../<EXPERIMENT_NAME>/street-gaussians-ns/<run_dir>
#                未提供时自动选择 step 最高的 run_dir。
#                也可通过环境变量 RUN_DIR 指定（优先级同第 2 参数）。
set -euo pipefail
PS4='+ $LINENO: '

CONDA_ENV=${CONDA_ENV:-/mnt/iag/yuanweizhong/miniconda3/envs/gs-reconstruction}
if [ -f /mnt/iag/yuanweizhong/miniconda3/etc/profile.d/conda.sh ]; then
    # shellcheck source=/dev/null
    source /mnt/iag/yuanweizhong/miniconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV"
fi
PYTHON_BIN=${PYTHON_BIN:-/mnt/iag/yuanweizhong/miniconda3/envs/gs-reconstruction/bin/python3}

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}
export C_INCLUDE_PATH=${CUDA_HOME}/include:${C_INCLUDE_PATH:-}
export CPLUS_INCLUDE_PATH=${CUDA_HOME}/include:${CPLUS_INCLUDE_PATH:-}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0}

DATASET_DIR=${1:-/mnt/iag/yuanweizhong/datasets/case_2}
CODE_ROOT=/mnt/iag/yuanweizhong/code
SCRIPT_DIR="$CODE_ROOT/gsr/script"
GS_DATA_DIR_NAME=${GS_DATA_DIR_NAME:-3dgs_format_v1}
GS_DATA_ROOT="${DATASET_DIR}/${GS_DATA_DIR_NAME}"
EXPERIMENT_NAME=${EXPERIMENT_NAME:-v1}
SMOKE_SEED=${SMOKE_SEED:-}
SMOKE_TIMESTAMP=${SMOKE_TIMESTAMP:-}
CUDA_ID=${CUDA_ID:-0}

# 用户可显式指定 run_dir（绝对路径或相对 street-gaussians-ns 的子目录名）。
# 优先级: RUN_DIR 环境变量 > 第 2 个位置参数 > 自动查找 step 最高的 run_dir。
RUN_DIR=${RUN_DIR:-${2:-}}

NVS_TEMPLATE=${NVS_TEMPLATE:-"$CODE_ROOT/street_gaussians_ns/scripts/nvs_template_pvb_11v.json"}

find_latest_run_dir() {
    local base="$GS_DATA_ROOT/${EXPERIMENT_NAME}/street-gaussians-ns"
    "$PYTHON_BIN" - "$base" <<'PY'
import sys
from pathlib import Path

base = Path(sys.argv[1])
best_dir, best_step = None, -1
for run_dir in base.iterdir():
    if not run_dir.is_dir():
        continue
    ckpt_dir = run_dir / "nerfstudio_models"
    if not ckpt_dir.is_dir():
        continue
    for ckpt in ckpt_dir.glob("step-*.ckpt"):
        step = int(ckpt.stem.split("-")[-1])
        if step > best_step:
            best_step, best_dir = step, run_dir
if best_dir:
    print(f"{best_dir}/")
PY
}

resolve_run_dir() {
    local input="$1"
    [ -z "$input" ] && return 1
    # 绝对路径：直接使用
    if [ -d "$input" ]; then
        if [ -f "$input/config.yml" ]; then
            echo "${input%/}/"
            return 0
        fi
        return 1
    fi
    # 相对名：拼到 street-gaussians-ns 下
    local base="$GS_DATA_ROOT/${EXPERIMENT_NAME}/street-gaussians-ns"
    local cand="$base/$input"
    if [ -d "$cand" ] && [ -f "$cand/config.yml" ]; then
        echo "${cand%/}/"
        return 0
    fi
    return 1
}

echo "[smoke-11v] dataset=$DATASET_DIR gs_root=$GS_DATA_ROOT"
if [ -n "$RUN_DIR" ]; then
    run_dir=$(resolve_run_dir "$RUN_DIR" || true)
    if [ -z "${run_dir:-}" ]; then
        echo "Error: 用户指定的 run_dir 无效: $RUN_DIR" >&2
        echo "  应为绝对路径或 $GS_DATA_ROOT/${EXPERIMENT_NAME}/street-gaussians-ns/ 下的子目录名" >&2
        exit 1
    fi
    echo "[smoke-11v] using user-specified run_dir: $run_dir"
else
    run_dir=$(find_latest_run_dir)
    if [ -z "${run_dir:-}" ]; then
        echo "Error: 未找到任何含 checkpoint 的 run_dir，可通过 RUN_DIR=... 或第 2 个参数指定" >&2
        exit 1
    fi
    echo "[smoke-11v] no RUN_DIR given, using latest: $run_dir"
fi
config_path="${run_dir}config.yml"
if [ ! -f "$config_path" ]; then
    echo "Error: config not found: $config_path"
    exit 1
fi
echo "[smoke-11v] checkpoint run: $run_dir"

compute_args=("$GS_DATA_ROOT")
[ -n "$SMOKE_TIMESTAMP" ] && compute_args+=(--timestamp "$SMOKE_TIMESTAMP")
[ -n "$SMOKE_SEED" ] && compute_args+=(--seed "$SMOKE_SEED")

meta_file=$(mktemp)
trap 'rm -f "$meta_file"' EXIT
"$PYTHON_BIN" "$SCRIPT_DIR/compute_smoke_11v_render_indices.py" "${compute_args[@]}" --output-json "$meta_file" >/dev/null
meta_json=$(cat "$meta_file")
echo "$meta_json"
timestamp=$("$PYTHON_BIN" -c "import json,sys; print(json.load(open(sys.argv[1]))['timestamp'])" "$meta_file")
read -r -a image_indices <<< "$("$PYTHON_BIN" -c "import json,sys; print(' '.join(map(str,json.load(open(sys.argv[1]))['indices'])))" "$meta_file")"

echo "[smoke-11v] timestamp=$timestamp indices=${image_indices[*]}"
bash "$SCRIPT_DIR/render_smoke_11v.sh" "$config_path" "$NVS_TEMPLATE" "$CUDA_ID" "${image_indices[@]}"

rgb_root="${run_dir}renders/all"
echo "[smoke-11v] verify outputs under $rgb_root"
"$PYTHON_BIN" - "$rgb_root" "$meta_file" <<'PY'
import json
import sys
from pathlib import Path

rgb_root = Path(sys.argv[1])
meta = json.loads(Path(sys.argv[2]).read_text())
missing = []
for frame in meta["frames"]:
    cam = frame["camera"]
    ts = meta["timestamp"]
    found = list(rgb_root.rglob(f"*/{cam}/{ts}.jpg")) + list(rgb_root.rglob(f"*/{cam}/{ts}.png"))
    if not found:
        missing.append(cam)
    else:
        print(f"  OK {cam}/{ts}: {found[0]}")
if missing:
    print(f"FAIL: missing render for cameras: {missing}", file=sys.stderr)
    sys.exit(1)
print(f"PASS: 11v smoke render complete, timestamp={meta['timestamp']}")
PY
