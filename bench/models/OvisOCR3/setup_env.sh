#!/usr/bin/env bash
# 根据《推理使用说明.md》第 1～3 节搭建 OvisOCR3 环境并下载权重。
set -euo pipefail
trap 'printf "环境搭建失败（第 %s 行），请检查上方错误后重试。\n" "$LINENO" >&2' ERR

usage() {
    cat <<'HELP'
用法：bash setup_env.sh [选项]

选项：
  --skip-download  安装并检查环境，但跳过模型权重下载
  --help           显示帮助

环境变量：
  OCR_PYTHON       Python 3.10 命令或路径（默认 python3.10）
  VENV_DIR         虚拟环境目录（默认 .venv-ovisocr3）
  WEIGHTS_DIR      模型目录（默认 weights）
  MAX_RETRIES      模型下载失败重试次数（默认 3）

脚本需要 Linux/Bash、Python 3.10（含 venv/ensurepip）和可用 NVIDIA GPU。
HELP
}

skip_download=0
while (($#)); do
    case "$1" in
        --skip-download) skip_download=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf '未知参数：%s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_cmd="${OCR_PYTHON:-python3.10}"
venv_dir="${VENV_DIR:-$base_dir/.venv-ovisocr3}"
weights_dir="${WEIGHTS_DIR:-$base_dir/weights}"
max_retries="${MAX_RETRIES:-3}"

[[ "$(uname -s)" == Linux ]] || { echo '需要 Linux 系统。' >&2; exit 1; }
[[ "$max_retries" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_RETRIES 必须为正整数。' >&2; exit 1; }
[[ -f "$base_dir/batch_infer.py" && -f "$base_dir/ovisocr3.py" ]] || {
    echo '未找到 batch_infer.py 或 ovisocr3.py。' >&2; exit 1;
}
command -v "$python_cmd" >/dev/null || { echo "找不到 Python：$python_cmd" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo '找不到 nvidia-smi，请先准备 NVIDIA 驱动。' >&2; exit 1; }
python_cmd="$(command -v "$python_cmd")"
# 单独验证 venv/ensurepip；系统 Python 可能需要额外安装 python3.10-venv。
if ! "$python_cmd" - <<'PY'
import ensurepip, venv
PY
then
    echo '当前 Python 缺少 venv 或 ensurepip。Debian/Ubuntu 请安装：sudo apt-get install -y python3.10-venv' >&2
    exit 1
fi
"$python_cmd" - <<'PY'
import sys, ensurepip, venv
if sys.version_info[:2] != (3, 10):
    raise SystemExit(f'需要 Python 3.10，当前为 {sys.version_info[0]}.{sys.version_info[1]}。请用 OCR_PYTHON 指定。')
print('Python:', sys.version)
PY
nvidia-smi

printf '\n[1/4] 使用 Python 3.10 创建或复用虚拟环境：%s\n' "$venv_dir"
if [[ ! -x "$venv_dir/bin/python" ]]; then
    "$python_cmd" -m venv "$venv_dir"
fi
[[ -x "$venv_dir/bin/python" ]] || { echo "虚拟环境创建失败：$venv_dir" >&2; exit 1; }
venv_python="$venv_dir/bin/python"
"$venv_python" -m pip install --upgrade pip

printf '\n[2/4] 安装固定版本依赖\n'
"$venv_python" -m pip install \
    'vllm==0.22.1' \
    'transformers==4.57.6' \
    'pillow==12.3.0' \
    'huggingface-hub==0.36.2'
# FlashInfer JIT 编译需使用与 PyTorch cu130 运行时一致的 CUDA 13.0 工具链。
# 部分依赖允许安装最新 nvcc，可能导致 13.5 编译器混用 13.0 头文件。
"$venv_python" -m pip install \
    'nvidia-cuda-nvcc==13.0.88' \
    'nvidia-cuda-crt==13.0.88' \
    'nvidia-nvvm==13.0.88' \
    'nvidia-cuda-cccl==13.0.85'
"$venv_python" -m pip check
"$venv_python" - <<'PY'
import torch, vllm, transformers
import PIL
print('torch:', torch.__version__)
print('vLLM:', vllm.__version__)
print('transformers:', transformers.__version__)
print('Pillow:', PIL.__version__)
print('CUDA runtime:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('CUDA 不可用，请检查 NVIDIA 驱动、GPU 可见性和 PyTorch 构建。')
print('GPU:', torch.cuda.get_device_name(0))
PY
"$venv_python" "$base_dir/batch_infer.py" --help >/dev/null

if (( skip_download )); then
    printf '\n[3/4] 已跳过模型下载（--skip-download）\n'
else
    printf '\n[3/4] 下载 OvisOCR3 模型到：%s\n' "$weights_dir"
    mkdir -p "$weights_dir"
    # hf 命令由 huggingface-hub 提供；重复运行会复用已下载文件。
    for attempt in $(seq 1 "$max_retries"); do
        if "$venv_dir/bin/hf" download ATH-MaaS/OvisOCR3 --local-dir "$weights_dir"; then
            break
        fi
        if (( attempt == max_retries )); then
            echo '模型下载失败，已达到重试次数。' >&2
            exit 1
        fi
        printf '模型下载失败，将在 5 秒后重试（%s/%s）...\n' "$attempt" "$max_retries" >&2
        sleep 5
    done
    printf '\n[4/4] 检查模型关键文件\n'
    required=(model.safetensors config.json tokenizer_config.json preprocessor_config.json chat_template.jinja prompts/document_markdown.txt)
    for relative in "${required[@]}"; do
        [[ -f "$weights_dir/$relative" ]] || {
            echo "模型缺少关键文件：$weights_dir/$relative" >&2
            exit 1
        }
    done
    ls -lh "$weights_dir/model.safetensors" "$weights_dir/config.json" "$weights_dir/prompts/document_markdown.txt"
fi

"$venv_python" -m pip freeze > "$base_dir/requirements.ovisocr3.resolved.txt"
# 激活当前脚本进程的虚拟环境；通过 bash 执行无法修改父终端环境。
source "$venv_dir/bin/activate"
printf '\n环境搭建完成。\n虚拟环境：%s\n模型目录：%s\n激活命令：source %s/bin/activate\n' "$venv_dir" "$weights_dir" "$venv_dir"
printf '已在脚本进程中激活虚拟环境；如通过 bash 运行，请在当前终端执行：\nsource %q\n' "$venv_dir/bin/activate"
