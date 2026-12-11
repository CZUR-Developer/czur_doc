#!/usr/bin/env bash
# 获取官方代码，创建 TeleOCR 环境并下载模型。
set -euo pipefail
trap 'printf "环境搭建失败（第 %s 行），请检查上方错误后重试。\n" "$LINENO" >&2' ERR

usage() {
    cat <<'HELP'
用法：bash setup_env.sh [选项]

选项：
  --skip-download  安装并验证环境，但跳过 TeleOCR 模型下载
  --help           显示帮助

环境变量：
  OCR_PYTHON       Python 3.10 命令或路径（默认 python3.10）
  VENV_DIR         虚拟环境目录（默认 .venv-teleocr）
  WEIGHTS_DIR      模型目录（默认 weights/TeleOCR）
  MAX_RETRIES      模型下载最大尝试次数（默认 3）

脚本需要 Linux/Bash、Git、网络、Python 3.10（含 venv/ensurepip）和 NVIDIA GPU。
先克隆 https://github.com/caipeng328/TeleOCR，将 TeleOCR、TeleOCR-vllm、
infer.py、pyproject.toml、requirements.txt 复制到脚本目录；原有同名内容会备份。
--skip-download 仅跳过模型下载，不跳过源码获取。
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
venv_dir="${VENV_DIR:-$base_dir/.venv-teleocr}"
weights_dir="${WEIGHTS_DIR:-$base_dir/weights/TeleOCR}"
max_retries="${MAX_RETRIES:-3}"
# 在切换工作目录前将用户传入的相对路径转成绝对路径。
[[ "$venv_dir" == /* ]] || venv_dir="$PWD/$venv_dir"
[[ "$weights_dir" == /* ]] || weights_dir="$PWD/$weights_dir"

[[ "$(uname -s)" == Linux ]] || { echo '需要 Linux 系统。' >&2; exit 1; }
[[ "$max_retries" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_RETRIES 必须为正整数。' >&2; exit 1; }
command -v "$python_cmd" >/dev/null || { echo "找不到 Python：$python_cmd" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo '找不到 nvidia-smi，请先准备 NVIDIA 驱动。' >&2; exit 1; }
python_cmd="$(command -v "$python_cmd")"
if ! "$python_cmd" - <<'PY'
import ensurepip, venv
PY
then
    echo '当前 Python 缺少 venv 或 ensurepip。Debian/Ubuntu 请安装：sudo apt-get install -y python3.10-venv' >&2
    exit 1
fi
"$python_cmd" - <<'PY'
import sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit(f'需要 Python 3.10，当前为 {sys.version_info[0]}.{sys.version_info[1]}。请用 OCR_PYTHON 指定。')
print('Python:', sys.version)
PY
nvidia-smi

printf '\n[1/6] 克隆官方工程并复制代码和配置\n'
command -v git >/dev/null || { echo '缺少 Git，请先安装 git。' >&2; exit 1; }
source_stage="$(mktemp -d "$base_dir/.teleocr-source.XXXXXXXX")"
trap 'rm -rf -- "$source_stage"' EXIT
git clone --depth 1 https://github.com/caipeng328/TeleOCR.git "$source_stage/upstream"
source_items=(TeleOCR TeleOCR-vllm infer.py pyproject.toml requirements.txt)
# 先检查并暂存所有指定内容，完整后再替换本地文件。
for item in "${source_items[@]}"; do
    if [[ "$item" == TeleOCR || "$item" == TeleOCR-vllm ]]; then
        [[ -d "$source_stage/upstream/$item" ]] || { echo "官方工程缺少目录：$item" >&2; exit 1; }
    else
        [[ -f "$source_stage/upstream/$item" ]] || { echo "官方工程缺少文件：$item" >&2; exit 1; }
    fi
    cp -a -- "$source_stage/upstream/$item" "$source_stage/$item"
done
source_commit="$(git -C "$source_stage/upstream" rev-parse HEAD)"
backup_dir="$(mktemp -d "$base_dir/source_backup_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
for item in "${source_items[@]}"; do
    if [[ -e "$base_dir/$item" || -L "$base_dir/$item" ]]; then
        mv -- "$base_dir/$item" "$backup_dir/$item"
    fi
    mv -- "$source_stage/$item" "$base_dir/$item"
done
printf '%s\n' "$source_commit" > "$base_dir/teleocr-source.commit.txt"
printf '已复制官方代码，提交：%s\n原有内容备份：%s\n' "$source_commit" "$backup_dir"
rm -rf -- "$source_stage"
trap - EXIT

printf '\n[2/6] 创建或复用虚拟环境：%s\n' "$venv_dir"
if [[ ! -x "$venv_dir/bin/python" ]]; then
    "$python_cmd" -m venv "$venv_dir"
fi
[[ -x "$venv_dir/bin/python" ]] || { echo "虚拟环境创建失败：$venv_dir" >&2; exit 1; }
venv_python="$venv_dir/bin/python"
"$venv_python" -m pip install --upgrade pip

printf '\n[3/6] 安装 TeleOCR 项目和固定版本依赖\n'
cd -- "$base_dir"
"$venv_python" -m pip install -e . 'vllm==0.11.0' 'transformers==4.57.1' 'huggingface_hub==0.36.2'

printf '\n[4/6] 检查依赖、CUDA 和 TeleOCR 插件\n'
"$venv_python" -m pip check
"$venv_python" - <<'PY'
import torch, vllm, transformers
from importlib.metadata import entry_points
print('torch:', torch.__version__)
print('vLLM:', vllm.__version__)
print('transformers:', transformers.__version__)
print('CUDA:', torch.cuda.is_available())
plugins = [e.name for e in entry_points(group='vllm.general_plugins')]
print('plugins:', plugins)
if not torch.cuda.is_available():
    raise SystemExit('CUDA 不可用，请检查 NVIDIA 驱动、GPU 可见性和 PyTorch 构建。')
if 'TeleOCR_vllm' not in plugins:
    raise SystemExit('未发现 TeleOCR_vllm vLLM 插件，请检查项目安装。')
PY
VLLM_PLUGINS=TeleOCR_vllm "$venv_python" "$base_dir/infer.py" --help >/dev/null

if (( skip_download )); then
    printf '\n[5/6] 已跳过模型下载（--skip-download）\n'
else
    printf '\n[5/6] 下载 TeleOCR 模型到：%s\n' "$weights_dir"
    mkdir -p "$weights_dir"
    for attempt in $(seq 1 "$max_retries"); do
        if "$venv_dir/bin/hf" download StarDoc-AI/TeleOCR --local-dir "$weights_dir"; then
            break
        fi
        if (( attempt == max_retries )); then
            echo '模型下载失败，已达到重试次数。' >&2
            exit 1
        fi
        printf '模型下载失败，将在 5 秒后重试（%s/%s）...\n' "$attempt" "$max_retries" >&2
        sleep 5
    done
    [[ -n "$(find "$weights_dir" -type f -print -quit 2>/dev/null)" ]] || {
        echo "模型目录为空：$weights_dir" >&2
        exit 1
    }
fi

printf '\n[6/6] 保存已解析依赖版本\n'
"$venv_python" -m pip freeze > "$base_dir/requirements.teleocr.resolved.txt"
printf '\n环境搭建完成。\n虚拟环境：%s\n模型目录：%s\n激活命令：source %s/bin/activate\n' "$venv_dir" "$weights_dir" "$venv_dir"
