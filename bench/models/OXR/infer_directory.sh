#!/usr/bin/env bash
set -euo pipefail
usage() {
    cat <<'HELP'
用法：bash infer_directory.sh 图片目录 输出目录 [infer_directory.py 的可选参数]
例如：bash infer_directory.sh /data/images /data/results --limit 2
可选参数：--limit N、--overwrite、--keep-header-footer。
环境变量（路径请用绝对路径）：
  MODEL_PATH      默认脚本同级 OXR-1.0
  OXR_PYTHON      默认 .venv-oxr/bin/python
  VLLM_PYTHON     默认 .venv-vllm/bin/python
  LAYOUT_PYTHON   默认 .venv-layout/bin/python
  CONFIG_PATH     默认读取脚本同级 config.yaml，缺失时使用 OXR 默认配置；
                  显式指定的文件必须存在，服务 URL 会在运行配置中改为本地地址
  GPU_ID          vLLM GPU，默认 0
  LAYOUT_GPU_ID   版面 GPU，默认 0
  DFINE_DEVICE    cuda/cpu/auto，默认 cuda
  VLLM_PORT       默认 8080
  LAYOUT_PORT     默认 8081
  GPU_MEMORY_UTILIZATION 默认 0.70，需为版面模型预留资源
  MAX_NUM_SEQS    默认 16
  STARTUP_TIMEOUT 默认 1800 秒
脚本启动两个服务，推理后停止本次启动的进程组；不复用已有服务。
日志和运行配置保存在输出目录下独立的 service_logs_<时间戳>_<进程号>/。
HELP
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
if (( $# < 2 )); then usage >&2; exit 2; fi
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
input_dir="$(cd -- "$1" && pwd)"
mkdir -p -- "$2"
output_dir="$(cd -- "$2" && pwd)"
shift 2
case "$output_dir/" in "$input_dir/"*) echo '输出目录必须在输入目录之外。' >&2; exit 2 ;; esac
# 配置由本脚本生成，避免调用者传入另一个 --config 覆盖服务地址。
extra=()
while (( $# )); do
    case "$1" in
        --overwrite|--keep-header-footer) extra+=("$1"); shift ;;
        --limit) [[ $# -ge 2 ]] || { echo '--limit 缺少值。' >&2; exit 2; }; extra+=("$1" "$2"); shift 2 ;;
        *) echo "不支持的参数：$1" >&2; exit 2 ;;
    esac
done
cd -- "$base_dir"
oxr_python="${OXR_PYTHON:-$base_dir/.venv-oxr/bin/python}"
vllm_python="${VLLM_PYTHON:-$base_dir/.venv-vllm/bin/python}"
layout_python="${LAYOUT_PYTHON:-$base_dir/.venv-layout/bin/python}"
model="${MODEL_PATH:-$base_dir/OXR-1.0}"
vllm_port="${VLLM_PORT:-8080}"
layout_port="${LAYOUT_PORT:-8081}"
for executable in "$oxr_python" "$vllm_python" "$layout_python"; do
    [[ -x "$executable" ]] || { echo "解释器不存在：$executable；请先运行 setup_env.sh。" >&2; exit 1; }
done
command -v setsid >/dev/null || { echo '缺少 setsid（util-linux）。' >&2; exit 1; }
[[ -f "$model/chat_template.jinja" && -f "$model/layout_analysis/last.pth" && -f "$model/layout_analysis/metadata.json" ]] || { echo "模型不完整：$model" >&2; exit 1; }
log_dir="$output_dir/service_logs_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$log_dir"
run_config="$log_dir/config.yaml"
"$oxr_python" - "${CONFIG_PATH:-$base_dir/config.yaml}" "$run_config" "$vllm_port" "$layout_port" "${CONFIG_PATH:+explicit}" <<'PY'
import socket, sys, yaml
from pathlib import Path
from oxr.config.settings import Settings

config_path = Path(sys.argv[1])
if config_path.is_file():
    cfg = Settings.load_from_yaml(str(config_path))
elif sys.argv[5] == 'explicit':
    raise SystemExit(f'CONFIG_PATH 指定的配置文件不存在：{config_path}')
else:
    print(f'未找到 {config_path}，使用 OXR 默认配置。')
    cfg = Settings()
ports = [int(x) for x in sys.argv[3:5]]
if len(set(ports)) != 2 or any(not 1 <= p <= 65535 for p in ports):
    raise SystemExit('两个服务端口必须不同，且在 1～65535 之间。')
for port in ports:
    with socket.socket() as sock:
        sock.bind(('0.0.0.0', port))
cfg.oxr_model.url = f'http://127.0.0.1:{ports[0]}/v1'
cfg.oxr_model.model_name = 'oxr'
cfg.layout_analyze_model.url = f'http://127.0.0.1:{ports[1]}'
cfg.validate_for_server()
with open(sys.argv[2], 'w', encoding='utf-8') as stream:
    yaml.safe_dump(cfg.model_dump(mode='json'), stream, allow_unicode=True, sort_keys=False)
PY
pids=()
cleanup() {
    local result=$?
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    for ((i=0; i<20; i++)); do
        local alive=0
        for pid in "${pids[@]}"; do if kill -0 -- "-$pid" 2>/dev/null; then alive=1; fi; done
        (( alive )) || break
        sleep 1
    done
    for pid in "${pids[@]}"; do
        kill -KILL -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# 插件已由 setup_env.sh 安装，此处直接启动，避免每次推理改动环境依赖。
setsid env CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" VLLM_PLUGINS=oxr \
    "$vllm_python" -m vllm.entrypoints.openai.api_server --model "$model" \
    --trust-remote-code --served-model-name oxr --chat-template "$model/chat_template.jinja" \
    --dtype bfloat16 --max-model-len 16384 --attention-config '{"backend":"TRITON_ATTN"}' \
    --host 127.0.0.1 --port "$vllm_port" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.70}" --max-num-seqs "${MAX_NUM_SEQS:-16}" \
    >"$log_dir/vllm.log" 2>&1 &
pids+=("$!")
setsid env CUDA_VISIBLE_DEVICES="${LAYOUT_GPU_ID:-0}" MODEL_PATH="$model/layout_analysis/last.pth" \
    DFINE_DEVICE="${DFINE_DEVICE:-cuda}" "$layout_python" -m uvicorn dfine_la.api:app \
    --app-dir services/layout_analyze --host 127.0.0.1 --port "$layout_port" --workers 1 \
    >"$log_dir/layout.log" 2>&1 &
pids+=("$!")
printf '等待两个服务加载，日志目录：%s\n' "$log_dir"
"$oxr_python" - "$vllm_port" "$layout_port" "${STARTUP_TIMEOUT:-1800}" "${pids[@]}" <<'PY'
import json, os, sys, time
from urllib.request import urlopen
vport, lport, timeout, *pids = map(int, sys.argv[1:])
if timeout <= 0:
    raise SystemExit('STARTUP_TIMEOUT 必须为正整数。')
deadline = time.monotonic() + timeout
while time.monotonic() < deadline:
    for pid in pids:
        os.kill(pid, 0)
        # 子进程退出后在父 shell 回收前可能处于 zombie 状态。
        with open(f'/proc/{pid}/stat') as f:
            if f.read().rsplit(')', 1)[1].split()[0] == 'Z':
                raise SystemExit('模型服务提前退出，请检查服务日志。')
    try:
        with urlopen(f'http://127.0.0.1:{vport}/v1/models', timeout=3) as r:
            models = json.load(r)
        with urlopen(f'http://127.0.0.1:{lport}/health', timeout=3) as r:
            r.read()
        if any(item.get('id') == 'oxr' for item in models.get('data', [])):
            break
    except Exception:
        pass
    time.sleep(2)
else:
    raise SystemExit('等待模型服务超时，请检查服务日志。')
print('两个服务已就绪。')
PY
"$oxr_python" -u infer_directory.py "$input_dir" "$output_dir" --config "$run_config" "${extra[@]}"
printf '推理完成，正在停止本次启动的两个服务。\n'
