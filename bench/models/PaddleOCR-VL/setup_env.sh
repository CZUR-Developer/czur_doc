#!/usr/bin/env bash
# 安装当前 paddleocr-vl.py 使用的 v1.8 流水线和 vLLM 服务环境。
set -euo pipefail
trap 'printf "安装失败（第 %s 行），请检查上方错误后重试。\n" "$LINENO" >&2' ERR

usage() {
    cat <<'HELP'
用法：bash setup_env.sh [选项]

  --skip-download     跳过视觉语言模型下载，检查已有权重
  --warmup-pipeline   安装后初始化 v1.8 流水线，按需下载 PaddleX 辅助模型
                     建议先启动 vLLM 服务再单独重跑此步骤
  -h, --help          显示帮助

环境变量：
  OCR_PYTHON         已有 Python 3.10 命令或绝对路径（默认 python3.10）
  PADDLE_INDEX_URL   Paddle GPU 软件源
                     默认 https://www.paddlepaddle.org.cn/packages/stable/cu129/
  HF_ENDPOINT        Hugging Face 下载端点（由 hf 读取）
  PIPELINE_DEVICE    预热设备（默认 gpu:0）
  VL_SERVER_URL      预热使用的服务地址（默认 http://localhost:8000/v1）

脚本不安装系统 Python 或 NVIDIA 驱动，不启动 vLLM 服务。
所有环境和主模型均保存在脚本所在目录，辅助模型使用 PaddleX 默认缓存。
HELP
}

skip_download=0
warmup=0
while (($#)); do
    case "$1" in
        --skip-download) skip_download=1; shift ;;
        --warmup-pipeline) warmup=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf '未知参数：%s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$base_dir"
python_cmd="${OCR_PYTHON:-python3.10}"
command -v "$python_cmd" >/dev/null || {
    printf '找不到 %s，请通过 OCR_PYTHON 指定已有 Python 3.10。\n' "$python_cmd" >&2
    exit 1
}
"$python_cmd" - <<'PY'
import sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit(f'需要 Python 3.10，当前为 {sys.version}；请设置 OCR_PYTHON。')
import ensurepip
import venv
print('Python:', sys.version)
PY

prepare_venv() {
    local env_dir="$1"
    if [[ ! -x "$env_dir/bin/python" ]]; then
        "$python_cmd" -m venv "$env_dir"
    fi
    "$env_dir/bin/python" - <<'PY'
import sys
if sys.version_info[:2] != (3, 10) or sys.prefix == sys.base_prefix:
    raise SystemExit('已有环境必须是 Python 3.10 虚拟环境，请备份后重建。')
PY
    "$env_dir/bin/python" -m pip install --upgrade pip
}

printf '\n[1/3] 安装 PaddleOCR v1.8 流水线环境\n'
prepare_venv .venv-paddle
.venv-paddle/bin/python -m pip install paddlepaddle-gpu==3.3.0 \
    --index-url "${PADDLE_INDEX_URL:-https://www.paddlepaddle.org.cn/packages/stable/cu129/}"
.venv-paddle/bin/python -m pip install 'paddleocr[doc-parser]==3.8.0' 'paddlex==3.8.0'
.venv-paddle/bin/python -m pip check
.venv-paddle/bin/python "$base_dir/check_pipeline.py"
.venv-paddle/bin/python paddleocr-vl.py --help >/dev/null

printf '\n[2/3] 安装独立 vLLM 服务环境\n'
prepare_venv .venv-paddle-vllm
.venv-paddle-vllm/bin/python -m pip install 'vllm==0.11.1' huggingface_hub
.venv-paddle-vllm/bin/python -m pip check
VLLM_PLUGINS="" .venv-paddle-vllm/bin/python - <<'PY'
import torch, vllm
print('vLLM:', vllm.__version__)
print('torch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
PY

printf '\n[3/3] 下载 PaddleOCR-VL-1.8 完整模型仓库\n'
weights_dir="$base_dir/weights/PaddleOCR-VL-1.8"
if ((skip_download)); then
    echo '已跳过下载，检查已有权重。'
else
    .venv-paddle-vllm/bin/hf download PaddlePaddle/PaddleOCR-VL-1.8 --local-dir "$weights_dir"
fi
# 完整仓库由 hf 下载；这里只做基本检查，不代替加载和推理验证。
.venv-paddle-vllm/bin/python - "$weights_dir" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ('config.json', 'tokenizer_config.json', 'preprocessor_config.json'):
    path = root / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f'模型关键文件缺失或为空：{path}')
indices = list(root.glob('*.safetensors.index.json'))
if indices:
    shards = set()
    for index in indices:
        shards.update(json.loads(index.read_text())['weight_map'].values())
else:
    shards = {p.name for p in root.glob('*.safetensors')}
if not shards:
    raise SystemExit(f'未找到 safetensors 权重：{root}')
for name in shards:
    path = root / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f'权重分片缺失或为空：{path}')
print('模型基本文件检查通过：', root)
PY

if ((warmup)); then
    echo '初始化 v1.8 流水线，按需下载辅助模型（不执行图片推理）。'
    .venv-paddle/bin/python "$base_dir/check_pipeline.py" --warmup
else
    echo 'PaddleX 辅助模型将在首次初始化流水线时下载，通常缓存于 ~/.paddlex/official_models/。'
    echo '如需提前初始化，可在 vLLM 启动后重跑：bash setup_env.sh --skip-download --warmup-pipeline'
fi

printf '\n安装完成。主模型目录：%s\n' "$weights_dir"
echo '启动 GPU 推理前，请确认驱动兼容 CUDA 12.9，且两个环境的 CUDA 检查通过。'
echo '请按《推理使用说明.md》第 4 节先启动 vLLM，再按第 5 节运行图片推理。'
printf '流水线环境：source %q\n' "$base_dir/.venv-paddle/bin/activate"
printf '模型服务环境：source %q\n' "$base_dir/.venv-paddle-vllm/bin/activate"
