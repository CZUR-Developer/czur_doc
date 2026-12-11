#!/usr/bin/env bash
# 自动启动及清理 vLLM 服务，使用 PaddleOCR v1.8 推理目录图片。
set -euo pipefail

usage() {
    cat <<'HELP'
用法：bash infer_directory.sh INPUT_DIR OUTPUT_DIR [推理选项]

示例：
  bash infer_directory.sh /data/images /data/results --limit 2
  bash infer_directory.sh /data/images /data/results --resume
  bash infer_directory.sh /data/images /data/results --device gpu:0

递归处理整个输入目录；支持 jpg/jpeg/png/webp/bmp/tif/tiff。
输出目录必须位于输入目录之外，避免重跑时把输出图片作为输入。
推理选项：--limit N、--resume、--device DEVICE、
          --shard-index N、--num-shards N、--save-rectified-pages。
默认重新处理图片，--resume 跳过已完成结果。

环境变量：
  OCR_PYTHON  推理解释器（默认使用脚本目录的 .venv-paddle/bin/python）
  CUDA_VISIBLE_DEVICES  可见 GPU 编号，如 CUDA_VISIBLE_DEVICES=1

自动启动本地 vLLM，等待就绪后推理，结束、失败或中断后停止本次服务。
--server-url 必须使用默认 http://localhost:8000/v1。
VLLM_PYTHON 可指定服务解释器，VLLM_CUDA_VISIBLE_DEVICES 指定服务 GPU。
VLLM_GPU_MEMORY_UTILIZATION 默认 0.8，VLLM_START_TIMEOUT 默认 600 秒。
服务日志：OUTPUT_DIR/vllm.log。端口占用时退出，不停止已有服务。
HELP
}

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    usage
    exit 0
fi
if (($# < 2)); then
    usage >&2
    exit 2
fi
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_cmd="${OCR_PYTHON:-$base_dir/.venv-paddle/bin/python}"
command -v "$python_cmd" >/dev/null || {
    echo '找不到推理 Python，请先运行 setup_env.sh，或通过 OCR_PYTHON 指定已有环境。' >&2
    exit 1
}
input_dir="$1"
output_dir="$2"
shift 2
# 保留调用者工作目录，以便相对输入输出路径按调用位置解析。
"$python_cmd" - "$input_dir" "$output_dir" <<'PY'
import sys
from pathlib import Path
source, dest = (Path(p).expanduser().resolve() for p in sys.argv[1:])
if not source.is_dir():
    raise SystemExit(f'输入目录不存在：{source}')
if dest == source or source in dest.parents:
    raise SystemExit('输出目录必须位于输入目录之外。')
PY
# 固定本地端口，避免自动启动的服务与推理目标不一致。
for arg in "$@"; do
    case "$arg" in
        --server-url|--server-url=*) echo '自动服务模式请省略 --server-url（使用 localhost:8000）。' >&2; exit 2 ;;
    esac
done
vllm_python="${VLLM_PYTHON:-$base_dir/.venv-paddle-vllm/bin/python}"
command -v "$vllm_python" >/dev/null || { echo '找不到 vLLM Python，请先运行 setup_env.sh。' >&2; exit 1; }
command -v setsid >/dev/null || { echo '缺少 setsid（util-linux）。' >&2; exit 1; }
start_timeout="${VLLM_START_TIMEOUT:-600}"
[[ "$start_timeout" =~ ^[1-9][0-9]*$ ]] || { echo 'VLLM_START_TIMEOUT 必须为正整数。' >&2; exit 2; }
"$python_cmd" - <<'PY'
import socket
with socket.socket() as sock:
    try:
        sock.bind(('127.0.0.1', 8000))
    except OSError as exc:
        raise SystemExit(f'端口 8000 不可用，未启动服务：{exc}')
PY
mkdir -p -- "$output_dir"
service_pid=''
inference_pid=''
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -n "$inference_pid" ]]; then
        kill -TERM -- "-$inference_pid" 2>/dev/null || true
    fi
    if [[ -n "$service_pid" ]]; then
        echo '停止本次启动的 vLLM 服务...'
        kill -TERM -- "-$service_pid" 2>/dev/null || true
        for ((j=0; j<15; j++)); do
            if ! kill -0 -- "-$service_pid" 2>/dev/null; then break; fi
            sleep 1
        done
        kill -KILL -- "-$service_pid" 2>/dev/null || true
        wait "$service_pid" 2>/dev/null || true
    fi
    if [[ -n "$inference_pid" ]]; then
        kill -KILL -- "-$inference_pid" 2>/dev/null || true
        wait "$inference_pid" 2>/dev/null || true
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "启动 vLLM，日志：$output_dir/vllm.log"
VLLM_PLUGINS="" CUDA_VISIBLE_DEVICES="${VLLM_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}" \
setsid "$vllm_python" -m vllm.entrypoints.openai.api_server \
    --model "$base_dir/weights/PaddleOCR-VL-1.8" \
    --host 127.0.0.1 --port 8000 --trust-remote-code \
    --served-model-name PaddleOCR-VL-1.8-0.9B \
    --max-num-batched-tokens 16384 --no-enable-prefix-caching --mm-processor-cache-gb 0 \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.8}" \
    > "$output_dir/vllm.log" 2>&1 &
service_pid=$!
deadline=$((SECONDS + start_timeout))
while true; do
    if ! kill -0 "$service_pid" 2>/dev/null; then
        echo "vLLM 启动失败，请查看 $output_dir/vllm.log" >&2
        exit 1
    fi
    if "$python_cmd" - <<'PY'
import json
import sys
import urllib.request
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open('http://127.0.0.1:8000/v1/models', timeout=2) as response:
        models = json.load(response)
    assert any(m.get('id') == 'PaddleOCR-VL-1.8-0.9B' for m in models['data'])
except Exception:
    sys.exit(1)
PY
    then
        break
    fi
    if ((SECONDS >= deadline)); then
        echo "等待 vLLM 就绪超时，请查看 $output_dir/vllm.log" >&2
        exit 1
    fi
    sleep 2
done
echo 'vLLM 已就绪，开始图片推理。'
setsid "$python_cmd" "$base_dir/paddleocr-vl.py" \
    --source "$input_dir" --save-dir "$output_dir" --all-images "$@" &
inference_pid=$!
wait "$inference_pid"
inference_pid=''
