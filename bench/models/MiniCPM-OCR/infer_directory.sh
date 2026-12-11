#!/usr/bin/env bash
# SDK v1.0.5：读取原图 → 旋转校正 → CPU 版面分析 → vLLM 识别。
set -euo pipefail
trap 'printf "推理失败（第 %s 行），请检查上方错误。\n" "$LINENO" >&2' ERR

usage() {
    cat <<'HELP'
用法：bash infer_directory.sh 图片目录 [输出根目录]

默认递归处理全部图片，输出至 SDK/runs/<自动生成的任务名>/。
需要先运行 setup_env.sh；脚本自动启动本地 vLLM，等待就绪后推理，退出时停止本次服务。

可选环境变量：
  SERVER_URL       本地服务地址，默认 http://127.0.0.1:18499（不含 /v1）
                   只支持 http://127.0.0.1:端口 或 http://localhost:端口
  VLLM_PYTHON      默认 SDK/.venv-vllm/bin/python
  VLLM_MODEL_DIR   默认脚本同目录下的 models/MiniCPM-OCR-1.0
  VLLM_CUDA_VISIBLE_DEVICES 服务 GPU，默认继承 CUDA_VISIBLE_DEVICES，否则为 0
  VLLM_GPU_MEMORY_UTILIZATION 显存比例，默认 0.80
  VLLM_START_TIMEOUT 服务启动等待秒数，默认 600
  MODEL_NAME       服务模型名称，默认 minicpm-ocr
  LIMIT            图片数量，默认 0（全部），首次可设为 2
  RUN_TAG          任务名；默认时间戳加进程号，指定同名可续跑
  SDK_PYTHON       默认 SDK/.venv-sdk-cpu/bin/python
  LAYOUT_MODEL_DIR 默认脚本同目录下的 models/PP-DocLayoutV3_infer
  UPRIGHT_MODEL_DIR 整页方向模型本地目录（可选）
  DET_MODEL_DIR     文本检测模型本地目录（可选）
  TEXTLINE_MODEL_DIR 文本行方向模型本地目录（可选）

未指定旋转模型目录时，PaddleOCR 按官方模型名自动下载并缓存。
显式指定的模型目录必须已存在。输出目录必须在输入目录之外。
默认使用文档中的旋转门控与投票参数；并非每张图片都会发生旋转。
HELP
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
if (( $# < 1 || $# > 2 )); then usage >&2; exit 2; fi
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sdk_dir="$base_dir/MiniCPM-OCR-sdk-v1.0.5"
python_bin="${SDK_PYTHON:-$sdk_dir/.venv-sdk-cpu/bin/python}"
[[ -x "$python_bin" ]] || { printf 'SDK Python 不存在：%s；请先运行 setup_env.sh。\n' "$python_bin" >&2; exit 1; }
# 强制使用说明所对应的 SDK 源码，避免导入其他安装版本。
export PYTHONPATH="$sdk_dir/sdk${PYTHONPATH:+:$PYTHONPATH}"
export OCR_LAYOUT_DEVICE=cpu OCR_UPRIGHT_DEVICE=cpu
export SERVER_URL="${SERVER_URL:-http://127.0.0.1:18499}"
export MODEL_NAME="${MODEL_NAME:-minicpm-ocr}"
export LIMIT="${LIMIT:-0}"
export RUN_TAG="${RUN_TAG:-directory_upright_$(date +%Y%m%d_%H%M%S)_$$}"
export LAYOUT_MODEL_DIR="${LAYOUT_MODEL_DIR:-$base_dir/models/PP-DocLayoutV3_infer}"
vllm_python="${VLLM_PYTHON:-$sdk_dir/.venv-vllm/bin/python}"
model_dir="${VLLM_MODEL_DIR:-$base_dir/models/MiniCPM-OCR-1.0}"
[[ -x "$vllm_python" ]] || { echo "vLLM Python 不存在：$vllm_python" >&2; exit 1; }
[[ -d "$model_dir" ]] || { echo "模型目录不存在：$model_dir" >&2; exit 1; }
command -v setsid >/dev/null || { echo '缺少 setsid（util-linux）。' >&2; exit 1; }
start_timeout="${VLLM_START_TIMEOUT:-600}"
[[ "$start_timeout" =~ ^[1-9][0-9]*$ ]] || { echo 'VLLM_START_TIMEOUT 必须为正整数。' >&2; exit 2; }
# 在启动 GPU 服务前验证路径、任务名及本地端口。
service_port="$("$python_bin" - "$1" "${2:-$sdk_dir/runs}" <<'PY'
import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlsplit
source, root = (Path(p).expanduser().resolve() for p in sys.argv[1:])
if not source.is_dir():
    raise SystemExit(f'输入图片目录不存在：{source}')
if root == source or source in root.parents:
    raise SystemExit('输出根目录必须位于输入目录之外。')
tag = os.environ['RUN_TAG']
if not tag or tag in ('.', '..') or Path(tag).name != tag:
    raise SystemExit('RUN_TAG 必须是单个目录名。')
if int(os.environ['LIMIT']) < 0:
    raise SystemExit('LIMIT 必须为非负整数。')
url = urlsplit(os.environ['SERVER_URL'])
if url.scheme != 'http' or url.hostname not in {'localhost', '127.0.0.1'} or url.path not in ('', '/') or url.query or url.fragment or url.username:
    raise SystemExit('SERVER_URL 必须为 http://localhost:端口 或 http://127.0.0.1:端口，不含 /v1。')
port = url.port or 80
with socket.socket() as sock:
    try:
        sock.bind(('127.0.0.1', port))
    except OSError as exc:
        raise SystemExit(f'端口 {port} 不可用，未启动服务：{exc}')
print(port)
PY
)"
log_dir="${2:-$sdk_dir/runs}/$RUN_TAG"
mkdir -p -- "$log_dir"
service_log="$(cd -- "$log_dir" && pwd)/vllm.log"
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
echo "启动 vLLM，日志：$service_log"
VLLM_PLUGINS="" VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES="${VLLM_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}" \
setsid "$vllm_python" -m vllm.entrypoints.openai.api_server \
    --model "$model_dir" \
    --host 127.0.0.1 --port "$service_port" --trust-remote-code \
    --served-model-name "$MODEL_NAME" \
    --dtype bfloat16 --max-model-len 32768 \
    --max-num-seqs 16 --max-num-batched-tokens 8192 \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --trust-request-mm-kwargs \
    --mm-processor-kwargs '{"downsample_mode":"4x","max_slice_nums":9}' \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16]}'  \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.8}" \
    > "$service_log" 2>&1 &
service_pid=$!
deadline=$((SECONDS + start_timeout))
while true; do
    if ! kill -0 "$service_pid" 2>/dev/null; then
        echo "vLLM 启动失败，请查看 $service_log" >&2
        exit 1
    fi
    if "$python_bin" - <<'PY'
import json
import os
import sys
import urllib.request
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(os.environ['SERVER_URL'].rstrip('/') + '/v1/models', timeout=2) as response:
        models = json.load(response)
    assert any(m.get('id') == os.environ['MODEL_NAME'] for m in models['data'])
except Exception:
    sys.exit(1)
PY
    then
        break
    fi
    if ((SECONDS >= deadline)); then
        echo "等待 vLLM 就绪超时，请查看 $service_log" >&2
        exit 1
    fi
    sleep 2
done
# 使用 Python 序列化 YAML，正确处理中文、空格和引号等路径字符。
config_path="$("$python_bin" - "$1" "${2:-$sdk_dir/runs}" <<'PY'
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen
import yaml
from paddleocr import DocImgOrientationClassification, TextDetection, TextLineOrientationClassification
from minicpmvocr.pipeline.upright import UprightCorrector
from minicpmvocr.layouts.download import ensure_layout_model

source = Path(sys.argv[1]).expanduser().resolve()
root = Path(sys.argv[2]).expanduser().resolve()
if not source.is_dir():
    raise SystemExit(f'输入图片目录不存在：{source}')
if root == source or source in root.parents:
    raise SystemExit('输出根目录必须位于输入目录之外，避免递归扫描输出图片。')
limit = int(os.environ['LIMIT'])
if limit < 0:
    raise SystemExit('LIMIT 必须为非负整数。')
tag = os.environ['RUN_TAG']
if not tag or tag in ('.', '..') or Path(tag).name != tag:
    raise SystemExit('RUN_TAG 必须是单个目录名。')
url = os.environ['SERVER_URL'].rstrip('/')
name = os.environ['MODEL_NAME']
with urlopen(url + '/v1/models', timeout=15) as response:
    models = json.load(response)
if name not in {item['id'] for item in models.get('data', [])}:
    raise SystemExit(f'服务 {url} 未提供模型 {name}。')
upright = dict(enabled=True, device='cpu', doc_gate=True, gate_min_side=500,
               gate_min_lines=6, min_apply_deg=0.3, cls_long_side=1600,
               orientation_confirm=True, vote_lines=12, vote_min_lines=5,
               vote_axis_margin=1.5, vote_flip_majority=0.75)
for env, key in [('UPRIGHT_MODEL_DIR', 'model_dir'), ('DET_MODEL_DIR', 'det_model_dir'),
                 ('TEXTLINE_MODEL_DIR', 'textline_model_dir')]:
    if os.environ.get(env):
        path = Path(os.environ[env]).expanduser().resolve()
        if not path.is_dir():
            raise SystemExit(f'{env} 不存在：{path}')
        upright[key] = str(path)
layout = Path(os.environ['LAYOUT_MODEL_DIR']).expanduser().resolve()
# 下载器可能输出信息；标准输出仅返回配置路径。
from contextlib import redirect_stdout
with redirect_stdout(sys.stderr):
    ensure_layout_model(layout)
cfg = {
    'run': {'run_tag': tag, 'run_root': str(root), 'mode': 'full'},
    'input': {'image_dir': str(source), 'file_path': '', 'files_dir': '', 'manifest': '', 'limit': limit},
    'engine': {'type': 'vllm', 'model_name': name, 'server_url': url, 'server_urls': [url],
               'request_timeout_sec': 600, 'max_model_len': 32768},
    'upright': upright,
    'layout': {'enabled': True, 'provider': 'ppdoclayout3_paddlex', 'model_dir': str(layout),
               'device': 'cpu', 'threshold': 0.3},
    'pipeline': {'queue_mode': 'concurrent', 'max_workers': 8, 'page_workers': 1,
                 'overlap_layout': True, 'layout_workers': 1},
    'mm': {'downsample_mode': '4x', 'max_slice_nums': 9},
    'tts': {'enabled': False},
}
path = root / tag / 'directory_infer.yaml'
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists():
    if yaml.safe_load(path.read_text()) != cfg:
        raise SystemExit(f'已有任务配置不同，请换 RUN_TAG：{path}')
else:
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
print(path)
PY
)"
cd -- "$sdk_dir"
printf '配置文件：%s\n' "$config_path"
"$python_bin" -m minicpmvocr show-config --config "$config_path"
setsid "$python_bin" -m minicpmvocr run --config "$config_path" &
inference_pid=$!
wait "$inference_pid"
inference_pid=''
printf '\n推理完成，结果目录：%s\n' "$(dirname -- "$config_path")"
