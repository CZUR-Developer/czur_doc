#!/usr/bin/env bash
# 获取官方工程并创建独立的本地推理环境，供 infer_local.py 使用。
set -euo pipefail
trap 'printf "环境准备失败（第 %s 行），请检查上方错误后重试。\n" "$LINENO" >&2' ERR

usage() {
    cat <<'HELP'
用法：bash setup_env.sh [--skip-download] [--help]

克隆 https://github.com/sg56442/Sangfor-OCR，复制工程内容到脚本目录，
然后安装 infer_local.py 所需的独立 Python 3.12 环境并下载完整模型仓库。
源码同步需要 Git 和 rsync；排除 .git、.github、.gitignore、.gitattributes、
.gitmodules、.gitkeep；覆盖的本地内容保存到 source_backup_* 目录。
--skip-download 仅跳过模型下载，仍获取和同步源码。
  --skip-download  不下载，检查并校验已有模型

环境变量：
  OCR_PYTHON       系统已有 Python 3.12 命令或绝对路径（默认 python3.12）
  VENV_DIR         虚拟环境目录（默认脚本目录/.venv-sangfor）
  MODEL_DIR        模型仓库下载目录（默认脚本目录/Sangfor-OCR-model）

相对 VENV_DIR、MODEL_DIR 按脚本所在目录解析。
模型仓库：ModelScope zzxxhh0908/Sangfor-OCR，权重位于 weights/。
此环境不依赖原有 Conda；不安装系统 Python、驱动或 Docker，不启动服务。
推理需要 Linux x86_64 和 vLLM 支持的 NVIDIA GPU、兼容 CUDA 12.8 的驱动。
HELP
}
skip_download=0
for arg in "$@"; do
    case "$arg" in
        --skip-download) skip_download=1 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '未知参数：%s\n' "$arg" >&2; usage >&2; exit 2 ;;
    esac
done
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$base_dir"
python_cmd="${OCR_PYTHON:-python3.12}"
venv_dir="${VENV_DIR:-$base_dir/.venv-sangfor}"
model_dir="${MODEL_DIR:-$base_dir/Sangfor-OCR-model}"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
    echo '需要 Linux x86_64。' >&2; exit 1;
}
command -v "$python_cmd" >/dev/null || { echo "找不到 Python：$python_cmd" >&2; exit 1; }
"$python_cmd" - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit('需要 Python 3.12，请通过 OCR_PYTHON 指定。')
import ensurepip
import venv
print('Python:', sys.version)
PY

printf '\n[1/5] 克隆官方工程并同步源码\n'
for executable in git rsync; do
    command -v "$executable" >/dev/null || { echo "缺少命令：$executable，请先安装。" >&2; exit 1; }
done
source_stage="$(mktemp -d "$base_dir/.sangfor-source.XXXXXXXX")"
trap 'rm -rf -- "$source_stage"' EXIT
git clone --depth 1 https://github.com/sg56442/Sangfor-OCR.git "$source_stage/upstream"
source_commit="$(git -C "$source_stage/upstream" rev-parse HEAD)"
backup_dir="$(mktemp -d "$base_dir/source_backup_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
# 合并整个工程，包含普通隐藏文件；不删除仅存在于本地的文件。
# 排除规则匹配任意层级，避免将嵌套 Git 元数据复制到目标。
# rsync 的 backup-dir 保存所有被替换的文件，不破坏现有本地扩展。
rsync -a --backup --backup-dir="$backup_dir" \
    --exclude='.git' --exclude='.github' --exclude='.gitignore' \
    --exclude='.gitattributes' --exclude='.gitmodules' --exclude='.gitkeep' \
    "$source_stage/upstream/" "$base_dir/"
printf '%s\n' "$source_commit" > "$base_dir/sangfor-source.commit.txt"
printf '官方源码已同步，提交：%s\n被替换的本地内容备份：%s\n' "$source_commit" "$backup_dir"
rm -rf -- "$source_stage"
trap - EXIT

printf '\n[2/5] 创建或复用独立虚拟环境\n'
if [[ ! -x "$venv_dir/bin/python" ]]; then
    "$python_cmd" -m venv "$venv_dir"
fi
venv_dir="$(cd -- "$venv_dir" && pwd)"
venv_python="$venv_dir/bin/python"
"$venv_python" - <<'PY'
import sys
from pathlib import Path
if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
    raise SystemExit('目标必须为 Python 3.12 虚拟环境，请备份后重建。')
cfg = (Path(sys.prefix) / 'pyvenv.cfg').read_text().lower()
if 'include-system-site-packages = true' in cfg:
    raise SystemExit('目标环境启用了系统包继承，请使用新的 VENV_DIR 创建独立环境。')
PY
"$venv_python" -m pip install --upgrade pip

printf '\n[3/5] 安装本地推理依赖\n'
# 本地入口在同一解释器内运行服务和处理流程，不能混用两个容器的依赖清单。
"$venv_python" -m pip install -r "$base_dir/requirements-local.txt"
"$venv_python" -m pip install modelscope
"$venv_python" -m pip check

printf '\n[4/5] 下载完整模型仓库\n'
if ((skip_download)); then
    echo '已跳过下载，检查已有模型。'
else
    "$venv_dir/bin/modelscope" download --model zzxxhh0908/Sangfor-OCR --local_dir "$model_dir"
fi
"$venv_python" - "$model_dir/weights" <<'PY'
import hashlib
import sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ('model.safetensors', 'config.json', 'preprocessor_config.json', 'tokenizer_config.json'):
    path = root / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f'模型关键文件缺失或为空：{path}')
expected = '01dcb5addfa1d6133fd0930e79fa2484817cb0228af21cb4917fa73d04fa3147'
h = hashlib.sha256()
with (root / 'model.safetensors').open('rb') as handle:
    for block in iter(lambda: handle.read(8 << 20), b''):
        h.update(block)
if h.hexdigest() != expected:
    raise SystemExit(f'模型权重 SHA-256 校验失败：{h.hexdigest()}')
print('模型权重 SHA-256 校验通过。')
PY

printf '\n[5/5] 检查依赖导入和本地处理器\n'
VLLM_PLUGINS="" "$venv_python" - "$model_dir/weights" <<'PY'
import sys
import torch, torchvision, vllm, transformers
import mineru_vl_utils, cv2, numpy, lxml, bs4, fitz
from mineru_vl_utils.logits_processor.vllm_v1_no_repeat_ngram import VllmV1NoRepeatNGramLogitsProcessor
from transformers import AutoProcessor
AutoProcessor.from_pretrained(sys.argv[1], local_files_only=True)
print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('vLLM:', vllm.__version__)
print('transformers:', transformers.__version__)
print('CUDA:', torch.cuda.is_available())
if not torch.cuda.is_available():
    print('提示：CUDA 当前不可用，GPU 推理前请检查驱动和 GPU 可见性。')
PY
"$venv_python" "$base_dir/infer_local.py" --help >/dev/null
"$venv_python" -m pip freeze > "$venv_dir/requirements.resolved.txt"
# 激活安装脚本进程中的环境；bash 执行脚本不能修改父终端的环境。
source "$venv_dir/bin/activate"
printf '\n准备完成，已在脚本进程中激活 Python 虚拟环境。\n'
printf '如通过 bash 运行，请在当前终端执行以下命令激活环境：\nsource %q\n' "$venv_dir/bin/activate"
printf '模型权重目录：%s/weights\n' "$model_dir"
echo '请参照 docs/LOCAL_INFERENCE.md 先用 --limit 1 试跑。本脚本不启动推理服务。'
