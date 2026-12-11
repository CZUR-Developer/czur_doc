#!/usr/bin/env bash
# 从 GitHub 克隆工程，为 evaluation_pipeline 准备独立 vLLM / PaddleX 环境。
set -euo pipefail
trap 'printf "环境搭建失败（第 %s 行），请检查上方错误后重试。\n" "$LINENO" >&2' ERR
usage() {
    cat <<'HELP'
用法：bash setup_env.sh [--skip-download] [--with-layout] [--help]

从 GitHub 克隆 Xiaomi-OCR-0 工程，创建 Python 3.12 vLLM 环境并下载模型。
  --skip-download  仅跳过识别模型下载，仍准备工程和安装依赖
  --with-layout    额外创建 PaddleX GPU 版面环境，用于 2stage

环境变量（目录建议使用绝对路径）：
  OCR_PYTHON        默认 python3.12，需包含 venv/ensurepip
  XIAOMI_REPO_DIR   默认脚本同级 Xiaomi-OCR-0；已有工程不自动更新
  OCR_VENV_DIR      默认脚本同级 .venv-vllm
  LAYOUT_VENV_DIR   默认脚本同级 .venv-layout
  WEIGHTS_DIR       默认脚本同级 weights；自定义后推理需设置 MODEL_PATH
  MODEL_ID          默认 SeerRay-Lab/Xiaomi-OCR-0
  VLLM_SPEC         默认 vllm>=0.17.0，需支持 Qwen3.5
  PADDLE_INDEX_URL  默认 https://www.paddlepaddle.org.cn/packages/stable/cu126/
  PADDLE_SPEC       默认 paddlepaddle-gpu；需与 CUDA/驱动兼容

vLLM 需要兼容的 NVIDIA GPU/驱动。PaddleX 使用独立环境避免依赖冲突。
HELP
}
download=1
with_layout=0
for arg in "$@"; do
    case "$arg" in
        --skip-download) download=0 ;;
        --with-layout) with_layout=1 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '未知参数：%s\n' "$arg" >&2; usage >&2; exit 2 ;;
    esac
done
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_cmd="${OCR_PYTHON:-python3.12}"
repo_dir="$(realpath -m -- "${XIAOMI_REPO_DIR:-$base_dir/Xiaomi-OCR-0}")"
venv_dir="$(realpath -m -- "${OCR_VENV_DIR:-$base_dir/.venv-vllm}")"
layout_venv="$(realpath -m -- "${LAYOUT_VENV_DIR:-$base_dir/.venv-layout}")"
weights_dir="$(realpath -m -- "${WEIGHTS_DIR:-$base_dir/weights}")"
command -v "$python_cmd" >/dev/null
"$python_cmd" - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit('请通过 OCR_PYTHON 指定 Python 3.12。')
import venv, ensurepip
PY
printf '\n[1/4] 从 GitHub 准备工程\n'
if [[ ! -e "$repo_dir" ]]; then
    command -v git >/dev/null || { echo '请先安装 git，以便从 GitHub 获取工程。' >&2; exit 1; }
    mkdir -p -- "$(dirname -- "$repo_dir")"
    git clone --depth 1 https://github.com/xiaomi-research/Xiaomi-OCR-0.git "$repo_dir"
else
    echo "工程目录已存在，使用现有工程：$repo_dir"
fi
[[ -f "$repo_dir/evaluation_pipeline/e2e_img2md.py" && -f "$repo_dir/requirements.txt" ]] || {
    echo "不是有效的 Xiaomi-OCR-0 工程：$repo_dir" >&2; exit 1;
}
create_env() {
    local target="$1"
    if [[ ! -x "$target/bin/python" ]]; then "$python_cmd" -m venv "$target"; fi
    "$target/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "已有虚拟环境必须使用 Python 3.12"'
    "$target/bin/python" -m pip install --upgrade pip
}
printf '\n[2/4] 安装 vLLM 和官方流水线依赖\n'
create_env "$venv_dir"
"$venv_dir/bin/python" -m pip install "${VLLM_SPEC:-vllm>=0.17.0}" -r "$repo_dir/requirements.txt" huggingface_hub
"$venv_dir/bin/python" -m pip check
"$venv_dir/bin/python" -m pip freeze > "$base_dir/requirements.vllm.resolved.txt"
printf '\n[3/4] 准备可选 PaddleX 环境\n'
if (( with_layout )); then
    [[ "$layout_venv" != "$venv_dir" ]] || { echo 'PaddleX 和 vLLM 必须使用不同环境。' >&2; exit 1; }
    create_env "$layout_venv"
    "$layout_venv/bin/python" -m pip install "${PADDLE_SPEC:-paddlepaddle-gpu}" \
        --index-url "${PADDLE_INDEX_URL:-https://www.paddlepaddle.org.cn/packages/stable/cu126/}"
    "$layout_venv/bin/python" -m pip install -r "$repo_dir/requirements-paddlex.txt"
    "$layout_venv/bin/python" -m pip check
    "$layout_venv/bin/python" -m pip freeze > "$base_dir/requirements.layout.resolved.txt"
    echo 'PP-DocLayoutV3 权重将在首次 2stage 推理时自动下载。'
fi
printf '\n[4/4] 下载识别模型\n'
if (( download )); then
    "$venv_dir/bin/hf" download "${MODEL_ID:-SeerRay-Lab/Xiaomi-OCR-0}" --local-dir "$weights_dir"
else
    echo '已指定 --skip-download，跳过识别模型下载。'
fi
printf '\n环境准备完成。\n官方工程：%s\nvLLM 环境：%s\n模型目录：%s\n' "$repo_dir" "$venv_dir" "$weights_dir"
