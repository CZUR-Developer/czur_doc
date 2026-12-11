#!/usr/bin/env bash
# TeleOCR 使用进程内 vLLM；模型随推理进程启动和退出，无需 HTTP 服务。
set -euo pipefail

usage() {
    cat <<'HELP'
用法：bash infer_directory.sh 图片目录 输出目录

环境变量：
  VENV_DIR                虚拟环境目录，默认脚本同级 .venv-teleocr
  OCR_PYTHON              推理解释器绝对路径，默认 VENV_DIR/bin/python
  MODEL_PATH              本地模型绝对路径或仓库 ID，默认脚本同级 weights/TeleOCR
  CUDA_VISIBLE_DEVICES    使用的 GPU 编号，默认 0
  LAYOUT_MODE             Detection 或 Segmentation，默认 Segmentation
  GPU_MEMORY_UTILIZATION  vLLM 显存利用率，默认 0.80
  MAX_MODEL_LEN           上下文长度，默认 16384

示例：
  bash infer_directory.sh /data/images /data/results
  CUDA_VISIBLE_DEVICES=1 MODEL_PATH=StarDoc-AI/TeleOCR bash infer_directory.sh /data/images /data/results

仅处理输入目录顶层图片/PDF，请勿混入其他文件，文件去掉扩展名后应唯一。
使用进程内 vLLM 异步引擎，无需启动 vllm serve；推理结束后引擎随进程退出。
日志写入输出目录下的 infer_<时间戳>_<进程号>.log。
HELP
}
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
if (( $# != 2 )); then usage >&2; exit 2; fi
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_dir="${VENV_DIR:-$base_dir/.venv-teleocr}"
python_bin="${OCR_PYTHON:-$venv_dir/bin/python}"
[[ "$python_bin" == /* ]] || python_bin="$PWD/$python_bin"
[[ -x "$python_bin" ]] || { echo "解释器不存在：$python_bin，请先运行 setup_env.sh。" >&2; exit 1; }
[[ -d "$1" ]] || { echo "输入目录不存在：$1" >&2; exit 1; }
input_dir="$(cd -- "$1" && pwd)"
mkdir -p -- "$2"
output_dir="$(cd -- "$2" && pwd)"
case "$output_dir/" in "$input_dir/"*) echo '输出目录必须位于输入目录之外。' >&2; exit 1 ;; esac
model_path="${MODEL_PATH:-$base_dir/weights/TeleOCR}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_PLUGINS=TeleOCR_vllm
layout_mode="${LAYOUT_MODE:-Segmentation}"
[[ "$layout_mode" == Detection || "$layout_mode" == Segmentation ]] || { echo 'LAYOUT_MODE 必须为 Detection 或 Segmentation。' >&2; exit 2; }
gpu_memory="${GPU_MEMORY_UTILIZATION:-0.80}"
max_model_len="${MAX_MODEL_LEN:-16384}"
"$python_bin" - "$gpu_memory" "$max_model_len" <<'PY'
import sys
memory = float(sys.argv[1])
if not 0 < memory <= 1:
    raise SystemExit('GPU_MEMORY_UTILIZATION 必须在 (0, 1] 内。')
if int(sys.argv[2]) <= 0:
    raise SystemExit('MAX_MODEL_LEN 必须为正整数。')
PY
log_file="$output_dir/infer_$(date +%Y%m%d_%H%M%S)_$$.log"
printf '输入：%s\n输出：%s\n模型：%s\n日志：%s\n' "$input_dir" "$output_dir" "$model_path" "$log_file"
cd -- "$base_dir"
# 推理与 tee 在前台运行：Ctrl+C 会传给同一前台进程组，进程退出后释放引擎资源。
"$python_bin" -u infer.py \
    --image_sub_path "$input_dir" \
    --result_save_path "$output_dir" \
    --use_async \
    --override \
    "model_path=$model_path" \
    BACKEND=vllm-async-engine \
    "LAYOUT_MODE=$layout_mode" \
    "GPU_MEMORY_UTILIZATION=$gpu_memory" \
    "MAX_MODEL_LEN=$max_model_len" 2>&1 | tee "$log_file"
# infer.py 会捕获单文件异常并继续，补充检查其失败标记。
if grep -q '^Failed: ' "$log_file"; then
    printf '部分文件推理失败，请检查日志：%s\n' "$log_file" >&2
    exit 1
fi
printf '推理进程已结束，进程内 vLLM 引擎已退出。结果目录：%s\n' "$output_dir"
