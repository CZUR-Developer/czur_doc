#!/usr/bin/env bash
# 获取官方工程、复制代码、创建环境并下载模型；系统需已有 Python 3.12。
set -euo pipefail
trap 'printf "安装失败（第 %s 行），请检查上方错误后重试。\n" "$LINENO" >&2' ERR

usage() {
    cat <<'HELP'
用法：bash setup_env.sh [--source huggingface|modelscope] [--skip-download] [--refresh-source]

  --source         模型下载来源，默认 huggingface
  --skip-download  使用已有的 OXR-1.0 模型，仍检查关键文件并安装全部环境
  --refresh-source 强制重新获取官方源码；默认复用已有完整源码
  -h, --help       显示帮助

环境变量：
  OXR_PYTHON       已安装的 Python 3.12 命令或绝对路径（默认 python3.12）
  HF_ENDPOINT     Hugging Face 下载端点（由 hf 下载工具读取）
  PIP_INDEX_URL   Python 包源；未设置时可使用 UV_INDEX_URL
  OXR_TORCH_INDEX_URL  版面环境 PyTorch 专用源，优先于 PIP_INDEX_URL/UV_INDEX_URL
                       默认使用上述包源，均未设置时使用 https://pypi.org/simple

所有文件均放在脚本所在的 OXR 目录，与运行时工作目录无关。
本地源码不完整或指定 --refresh-source 时，需要 Git 和网络克隆 https://github.com/SoMarkAI/OXR，
再将其中 oxr、services 及项目安装元数据复制到本目录，原有文件移至源码备份目录。
创建或复用 .venv-oxr、.venv-vllm、.venv-layout，模型保存到 OXR-1.0。
重复运行会复用虚拟环境及下载缓存。脚本不安装系统 Python、不启动服务。
HELP
}

download_source=huggingface
skip_download=0
refresh_source=0
while (($#)); do
    case "$1" in
        --source)
            if (($# < 2)); then echo '--source 缺少参数。' >&2; exit 2; fi
            download_source="$2"; shift 2 ;;
        --skip-download) skip_download=1; shift ;;
        --refresh-source) refresh_source=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf '未知参数：%s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
case "$download_source" in
    huggingface|modelscope) ;;
    *) echo '--source 仅支持 huggingface 或 modelscope。' >&2; exit 2 ;;
esac

base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$base_dir"
python_cmd="${OXR_PYTHON:-python3.12}"
# 本脚本调用 pip；兼容仅设置了 UV_INDEX_URL 的使用方式。
if [[ -z "${PIP_INDEX_URL:-}" && -n "${UV_INDEX_URL:-}" ]]; then
    export PIP_INDEX_URL="$UV_INDEX_URL"
fi
command -v "$python_cmd" >/dev/null || {
    printf '找不到 Python：%s；请通过 OXR_PYTHON 指定 Python 3.12。\n' "$python_cmd" >&2
    exit 1
}
"$python_cmd" - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit(f'需要 Python 3.12，当前为 {sys.version}；请设置 OXR_PYTHON。')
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
if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
    raise SystemExit('已有环境必须是 Python 3.12 虚拟环境；请另行备份后重建。')
PY
    "$env_dir/bin/python" -m pip install --upgrade pip
}

printf '\n[1/5] 准备官方源码\n'
source_complete=1
for file in pyproject.toml README.md LICENSE NOTICE oxr/cli/main.py services/layout_analyze/requirements.txt; do
    [[ -s "$base_dir/$file" ]] || source_complete=0
done
if (( source_complete && ! refresh_source )); then
    echo '复用本地完整源码，跳过 GitHub 克隆。需要更新时使用 --refresh-source。'
else
command -v git >/dev/null || { echo '缺少 Git，请先安装 git。' >&2; exit 1; }
# 克隆到独立临时目录，不 checkout/reset 当前项目，也不覆盖其他本地脚本和配置。
source_stage="$(mktemp -d "$base_dir/.oxr-source.XXXXXXXX")"
trap 'rm -rf -- "$source_stage"' EXIT
cloned=0
for attempt in 1 2 3; do
    if git -c http.version=HTTP/1.1 clone --depth 1 https://github.com/SoMarkAI/OXR.git "$source_stage/upstream"; then
        cloned=1
        break
    fi
    rm -rf -- "$source_stage/upstream"
    if (( attempt < 3 )); then
        printf 'GitHub 克隆失败，准备重试（%s/3）。\n' "$attempt" >&2
        sleep 2
    fi
done
(( cloned )) || { echo '无法获取官方源码，请检查 GitHub 网络连接；已有完整源码时可不加 --refresh-source 重试。' >&2; exit 1; }
source_files=(pyproject.toml README.md LICENSE NOTICE)
for file in "${source_files[@]}"; do
    [[ -f "$source_stage/upstream/$file" ]] || {
        printf '官方工程缺少安装文件：%s\n' "$file" >&2
        exit 1
    }
    cp -a -- "$source_stage/upstream/$file" "$source_stage/$file"
done
for directory in oxr services; do
    [[ -d "$source_stage/upstream/$directory" ]] || {
        printf '官方工程缺少目录：%s\n' "$directory" >&2
        exit 1
    }
    cp -a -- "$source_stage/upstream/$directory" "$source_stage/$directory"
done
source_commit="$(git -C "$source_stage/upstream" rev-parse HEAD)"
backup_dir="$(mktemp -d "$base_dir/source_backup_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
for item in oxr services "${source_files[@]}"; do
    if [[ -e "$base_dir/$item" || -L "$base_dir/$item" ]]; then
        mv -- "$base_dir/$item" "$backup_dir/$item"
    fi
    mv -- "$source_stage/$item" "$base_dir/$item"
done
printf '%s\n' "$source_commit" > "$base_dir/oxr-source.commit.txt"
printf '已复制官方代码，提交：%s\n原有目录备份：%s\n' "$source_commit" "$backup_dir"
rm -rf -- "$source_stage"
trap - EXIT

fi

printf '\n[2/5] 安装解析与批处理环境\n'
prepare_venv .venv-oxr
.venv-oxr/bin/python -m pip install .
.venv-oxr/bin/python -m pip install huggingface_hub
.venv-oxr/bin/python -m pip check
.venv-oxr/bin/python -m oxr.cli.main serve --help >/dev/null

printf '\n[3/5] 下载并检查完整模型仓库\n'
if ((skip_download)); then
    echo '已跳过下载，检查已有 OXR-1.0 目录。'
elif [[ "$download_source" == huggingface ]]; then
    .venv-oxr/bin/hf download SoMarkAI/OXR-1.0 --local-dir "$base_dir/OXR-1.0"
else
    .venv-oxr/bin/python -m pip install modelscope-hub
    .venv-oxr/bin/modelscope download SoMark/OXR-1.0 --local_dir "$base_dir/OXR-1.0"
fi
required=(
    model.safetensors config.json tokenizer_config.json chat_template.jinja
    plugins/vllm/pyproject.toml layout_analysis/last.pth layout_analysis/metadata.json
)
for relative in "${required[@]}"; do
    [[ -s "OXR-1.0/$relative" ]] || {
        printf '模型关键文件缺失或为空：%s/OXR-1.0/%s\n' "$base_dir" "$relative" >&2
        exit 1
    }
done

printf '\n[4/5] 安装 OXR 识别服务环境\n'
prepare_venv .venv-vllm
# vLLM、transformers 和对应 PyTorch 版本由模型插件声明。
.venv-vllm/bin/python -m pip install ./OXR-1.0/plugins/vllm
.venv-vllm/bin/python -m pip check
.venv-vllm/bin/python - <<'PY'
import torch, vllm, transformers
print('torch:', torch.__version__)
print('vLLM:', vllm.__version__)
print('transformers:', transformers.__version__)
print('CUDA:', torch.cuda.is_available())
PY

printf '\n[5/5] 安装版面分析服务环境\n'
prepare_venv .venv-layout
# 显式指定源时尊重用户配置，避免固定 cu130 源覆盖镜像设置。
torch_index_url="${OXR_TORCH_INDEX_URL:-${PIP_INDEX_URL:-https://pypi.org/simple}}"
.venv-layout/bin/python -m pip install torch==2.11.0 torchvision==0.26.0 \
    --index-url "$torch_index_url"
.venv-layout/bin/python -m pip install -r services/layout_analyze/requirements.txt
.venv-layout/bin/python -m pip check
.venv-layout/bin/python - <<'PY'
import torch, torchvision, cv2
print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('OpenCV:', cv2.__version__)
print('CUDA:', torch.cuda.is_available())
PY

printf '\n环境安装及模型下载完成，目录：%s\n' "$base_dir"
printf '批处理环境激活命令：source %q\n' "$base_dir/.venv-oxr/bin/activate"
