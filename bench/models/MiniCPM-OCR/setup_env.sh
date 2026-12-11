#!/usr/bin/env bash
# 根据同目录《推理使用说明.md》的第 1～3 节搭建环境。
set -euo pipefail
trap 'printf "环境搭建失败（第 %s 行），请检查上方错误后重新运行。\n" "$LINENO" >&2' ERR

usage() {
    cat <<'HELP'
用法：bash setup_env.sh [--skip-download] [--help]

默认从 GitHub 下载 sdk-v1.0.5 归档并解压，创建安装工具、SDK CPU、vLLM GPU 三个环境，验证后下载识别和版面模型。
vLLM 和 Transformers 固定提交源码自动从 GitHub 下载并缓存到
package/vllm.zip、package/transformers.zip（包含 .git）；已有归档会复用。
  --skip-download  仅安装和验证环境，跳过模型下载

可通过环境变量覆盖：
  OCR_PYTHON  Python 3.12 解释器路径或命令（默认 python3.12）
  MAX_JOBS    vLLM 编译并行数（默认 4）
  CC / CXX    C/C++ 编译器（默认 gcc-13 / g++-13）
  OCR_LIBCUDA 主机 libcuda.so.1 路径（由 SDK 安装脚本使用）
  VLLM_CUTLASS_SRC_DIR  已解压的 CUTLASS v4.7.1 源码目录（可选）
  CUTLASS_ARCHIVE_URL   CUTLASS 归档下载地址（默认 GitHub codeload）
  TRITON_KERNELS_SRC_DIR  Triton v3.5.1 的 python/triton_kernels/triton_kernels 目录
  TRITON_ARCHIVE_URL     Triton v3.5.1 归档下载地址（默认 GitHub codeload）
  DEEPGEMM_SRC_DIR       含固定版本 CUTLASS / DeepJIT 子模块的 DeepGEMM 源码目录
  DEEPSELECT_SRC_DIR / FMHA_SM100_SRC_DIR / FLASH_MLA_SRC_DIR / FLASH_KDA_SRC_DIR
  QUTLASS_SRC_DIR / TML_FA4_SRC_DIR / VLLM_FLASH_ATTN_SRC_DIR
              其余外部项目的完整本地源码目录（可选，需包含子模块）

未指定的 CUDA 外部源码及递归子模块使用固定提交归档，缓存到 package/；
子模块提交从 GitHub API 获取并缓存，归档通过 codeload 下载，使用 HTTP/1.1。

前提：Linux x86_64、NVIDIA GPU、兼容 CUDA 13.0 的驱动、Python venv/ensurepip。
Debian/Ubuntu 缺少构建工具时可先手动执行：
  sudo apt-get update
  sudo apt-get install -y git build-essential gcc-13 g++-13 curl ca-certificates unzip
Python 3.12 及其 venv 支持需按系统软件源另行安装。
HELP
}

download_models=1
for arg in "$@"; do
    case "$arg" in
        --skip-download) download_models=0 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '未知参数：%s\n' "$arg" >&2; usage >&2; exit 2 ;;
    esac
done

base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sdk_dir="$base_dir/MiniCPM-OCR-sdk-v1.0.5"
sdk_archive="$base_dir/package/sdk-v1.0.5.zip"
sdk_archive_url="https://github.com/OpenBMB/MiniCPM-OCR/archive/refs/tags/sdk-v1.0.5.zip"
bootstrap_dir="$base_dir/.venv-bootstrap"
export CC="${CC:-gcc-13}" CXX="${CXX:-g++-13}" MAX_JOBS="${MAX_JOBS:-4}"
export OCR_PYTHON="${OCR_PYTHON:-python3.12}"

fail() { printf '错误：%s\n' "$*" >&2; exit 1; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail '需要 Linux x86_64。'
[[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]] || fail 'MAX_JOBS 必须是正整数。'
if [[ ! -f "$sdk_dir/pyproject.toml" || ! -f "$sdk_dir/scripts/install.sh" ]]; then
    command -v unzip >/dev/null || fail '缺少命令：unzip；请参考 --help 安装前置依赖。'
    if [[ ! -f "$sdk_archive" ]]; then
        command -v curl >/dev/null || fail '缺少命令：curl；请参考 --help 安装前置依赖。'
        mkdir -p -- "$base_dir/package"
        printf '\n从 GitHub 下载 SDK：%s\n' "$sdk_archive_url"
        curl --http1.1 --fail --location --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 20 \
            "$sdk_archive_url" --output "$sdk_archive.part"
        mv -- "$sdk_archive.part" "$sdk_archive"
    fi
    printf '\n解压 SDK：%s\n' "$sdk_archive"
    # 保留已有文件，支持重复运行时补全尚未解压的文件。
    unzip -n -q "$sdk_archive" -d "$base_dir"
fi
[[ -f "$sdk_dir/pyproject.toml" && -f "$sdk_dir/scripts/install.sh" ]] || fail "SDK 不完整：$sdk_dir"
for executable in "$OCR_PYTHON" git "$CC" "$CXX" curl make nvidia-smi; do
    command -v "$executable" >/dev/null || fail "缺少命令：$executable；请参考 --help 安装前置依赖。"
done
OCR_PYTHON="$(command -v "$OCR_PYTHON")"
export OCR_PYTHON
"$OCR_PYTHON" - <<'PY'
import sys
import ensurepip
import venv
if sys.version_info[:2] != (3, 12):
    raise SystemExit('请使用说明指定的 Python 3.12；通过 OCR_PYTHON 指定解释器。')
print('Python:', sys.version)
PY
nvidia-smi
"$CC" --version
"$CXX" --version

printf '\n[1/4] 准备安装工具环境\n'
if [[ ! -x "$bootstrap_dir/bin/python" ]]; then
    "$OCR_PYTHON" -m venv "$bootstrap_dir"
fi
"$bootstrap_dir/bin/python" -m pip install --upgrade pip uv
export PATH="$bootstrap_dir/bin:$PATH"
cd -- "$sdk_dir"

printf '\n[2/4] 安装并验证 SDK / Paddle CPU 环境\n'
bash scripts/install.sh sdk-cpu
uv pip check --python .venv-sdk-cpu/bin/python
.venv-sdk-cpu/bin/python - <<'PY'
import paddle
print('Paddle:', paddle.__version__)
paddle.utils.run_check()
PY
.venv-sdk-cpu/bin/minicpmvocr --help

# 先准备固定提交归档，再解压校验；SDK 安装器复用已验证的仓库。
if [[ ! -d "$sdk_dir/sources/vllm" || ! -d "$sdk_dir/sources/transformers" ]]; then
    "$OCR_PYTHON" "$base_dir/prepare_sources.py" --package-dir "$base_dir/package" sources
fi
"$OCR_PYTHON" - "$base_dir/package" "$sdk_dir" <<'PYSOURCES'
from pathlib import Path, PurePosixPath
import os
import stat
import subprocess
import sys
import tempfile
import tomllib
import zipfile

package_dir, sdk_dir = map(Path, sys.argv[1:])
with (sdk_dir / "pyproject.toml").open("rb") as stream:
    pins = tomllib.load(stream)["tool"]["minicpm-ocr"]["sources"]
sources = sdk_dir / "sources"
sources.mkdir(exist_ok=True)

def validate(path, name):
    top = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode or Path(top.stdout.strip()).resolve() != path.resolve():
        raise SystemExit(f"{path} 不是独立 Git 源码仓库；请保留本地文件并移开后重试。")
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    expected = pins[name]["commit"]
    if head != expected:
        raise SystemExit(f"{name} 提交不匹配：当前 {head}，需要 {expected}；未覆盖已有文件。")
    subprocess.run(["git", "-C", str(path), "cat-file", "-e", head + "^{commit}"], check=True)
    required = ["pyproject.toml", "requirements/common.txt"] if name == "vllm" else ["pyproject.toml", "src/transformers/__init__.py"]
    for relative in required:
        if not (path / relative).is_file():
            raise SystemExit(f"源码缺少文件：{path / relative}")

with tempfile.TemporaryDirectory(prefix=".local-sources-", dir=sources) as temporary:
    staging = Path(temporary)
    pending = []
    for name in ("vllm", "transformers"):
        destination = sources / name
        if destination.is_symlink():
            raise SystemExit(f"{destination} 是符号链接，请移开后重试。")
        if destination.exists():
            validate(destination, name)
            print(f"复用本地 {name}：{pins[name]['commit']}", flush=True)
            continue
        archive = package_dir / f"{name}.zip"
        if not archive.is_file():
            raise SystemExit(f"缺少本地源码压缩包：{archive}；请运行 prepare_sources.py sources 下载。")
        print(f"解压本地源码：{archive}", flush=True)
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                relative = PurePosixPath(entry.filename)
                mode = entry.external_attr >> 16
                if (relative.is_absolute() or ".." in relative.parts or
                        not relative.parts or relative.parts[0] != name or
                        "\\" in entry.filename or stat.S_ISLNK(mode)):
                    raise SystemExit(f"压缩包包含不支持的路径或链接：{entry.filename}")
            bundle.extractall(staging)
            for entry in bundle.infolist():
                target = staging / entry.filename
                if target.is_file():
                    os.chmod(target, 0o755 if (entry.external_attr >> 16) & 0o111 else 0o644)
        checkout = staging / name
        validate(checkout, name)
        pending.append((checkout, destination))
    # 两个仓库均通过校验后才发布，不覆盖已有源码。
    for checkout, destination in pending:
        if destination.exists() or destination.is_symlink():
            raise SystemExit(f"目标目录在解压期间出现：{destination}；未覆盖。")
        checkout.rename(destination)
        print(f"已准备本地源码：{destination}", flush=True)
PYSOURCES

# PyPI 镜像不覆盖 CMake 的 GitHub 下载。使用固定版本归档，避免 Git 克隆中断。
if [[ -z "${VLLM_CUTLASS_SRC_DIR:-}" ]]; then
    cutlass_version=4.7.1
    cutlass_dir="$base_dir/package/cutlass-$cutlass_version"
    cutlass_archive="$base_dir/package/cutlass-$cutlass_version.tar.gz"
    if [[ ! -f "$cutlass_dir/CMakeLists.txt" ]]; then
        mkdir -p "$base_dir/package"
        if [[ ! -f "$cutlass_archive" ]]; then
            curl --http1.1 --fail --location --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 20 \
                "${CUTLASS_ARCHIVE_URL:-https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v$cutlass_version}" \
                --output "$cutlass_archive.part"
            mv -- "$cutlass_archive.part" "$cutlass_archive"
        fi
        "$OCR_PYTHON" - "$cutlass_archive" "$base_dir/package" <<'PYCUTLASS'
from pathlib import Path
import sys
import tarfile
import tempfile

archive, destination = map(Path, sys.argv[1:])
with tempfile.TemporaryDirectory(prefix=".cutlass-", dir=destination) as temporary:
    staging = Path(temporary)
    with tarfile.open(archive) as bundle:
        bundle.extractall(staging, filter="data")
    source = staging / "cutlass-4.7.1"
    for required in ("CMakeLists.txt", "include/cutlass/cutlass.h"):
        if not (source / required).is_file():
            raise SystemExit(f"CUTLASS 归档不完整：缺少 {required}")
    source.rename(destination / source.name)
PYCUTLASS
    fi
    export VLLM_CUTLASS_SRC_DIR="$cutlass_dir"
fi
[[ -f "$VLLM_CUTLASS_SRC_DIR/CMakeLists.txt" && -f "$VLLM_CUTLASS_SRC_DIR/include/cutlass/cutlass.h" ]] \
    || fail "CUTLASS 源码目录不完整：$VLLM_CUTLASS_SRC_DIR"
export VLLM_CUTLASS_SRC_DIR="$(cd -- "$VLLM_CUTLASS_SRC_DIR" && pwd)"
printf '\n使用本地 CUTLASS：%s\n' "$VLLM_CUTLASS_SRC_DIR"

# 注意：vLLM 要求的是 Python 包目录，而不是 Triton 仓库根目录。
if [[ -z "${TRITON_KERNELS_SRC_DIR:-}" ]]; then
    triton_dir="$base_dir/package/triton-3.5.1"
    triton_archive="$base_dir/package/triton-3.5.1.tar.gz"
    if [[ ! -f "$triton_dir/python/triton_kernels/triton_kernels/__init__.py" ]]; then
        mkdir -p "$base_dir/package"
        if [[ ! -f "$triton_archive" ]]; then
            curl --http1.1 --fail --location --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 20 \
                "${TRITON_ARCHIVE_URL:-https://codeload.github.com/triton-lang/triton/tar.gz/refs/tags/v3.5.1}" \
                --output "$triton_archive.part"
            mv -- "$triton_archive.part" "$triton_archive"
        fi
        "$OCR_PYTHON" - "$triton_archive" "$base_dir/package" <<'PYTRITON'
from pathlib import Path
import sys
import tarfile
import tempfile

archive, destination = map(Path, sys.argv[1:])
with tempfile.TemporaryDirectory(prefix=".triton-", dir=destination) as temporary:
    staging = Path(temporary)
    with tarfile.open(archive) as bundle:
        bundle.extractall(staging, filter="data")
    source = staging / "triton-3.5.1"
    package = source / "python/triton_kernels/triton_kernels"
    if not (package / "__init__.py").is_file():
        raise SystemExit("Triton 归档不完整：缺少 triton_kernels Python 包")
    source.rename(destination / source.name)
PYTRITON
    fi
    export TRITON_KERNELS_SRC_DIR="$triton_dir/python/triton_kernels/triton_kernels"
fi
[[ -f "$TRITON_KERNELS_SRC_DIR/__init__.py" ]] \
    || fail "TRITON_KERNELS_SRC_DIR 必须指向含 __init__.py 的 triton_kernels 包目录：$TRITON_KERNELS_SRC_DIR"
export TRITON_KERNELS_SRC_DIR="$(cd -- "$TRITON_KERNELS_SRC_DIR" && pwd)"
printf '\n使用本地 Triton kernels：%s\n' "$TRITON_KERNELS_SRC_DIR"

if [[ -z "${DEEPGEMM_SRC_DIR:-}" ]]; then
    "$OCR_PYTHON" "$base_dir/prepare_sources.py" --package-dir "$base_dir/package" deepgemm
    export DEEPGEMM_SRC_DIR="$base_dir/package/DeepGEMM-5cdb145704ec4672ecf4b61441599521ce635df6"
fi
for required in deep_gemm/_C.py third-party/cutlass/include/cutlass/cutlass.h third-party/deep_jit/include; do
    [[ -e "$DEEPGEMM_SRC_DIR/$required" ]] || fail "DeepGEMM 源码或子模块不完整：$DEEPGEMM_SRC_DIR/$required"
done
export DEEPGEMM_SRC_DIR="$(cd -- "$DEEPGEMM_SRC_DIR" && pwd)"
printf '\n使用本地 DeepGEMM：%s\n' "$DEEPGEMM_SRC_DIR"

# 一次准备其余 CUDA 外部项目，包括各自 Git 记录中的递归子模块。
# 在临时文件中生成环境变量；仅在所有依赖就绪后加载，避免复用失败结果。
deps_environment="$(mktemp "$base_dir/package/.vllm-deps-env.XXXXXX")"
if "$OCR_PYTHON" "$base_dir/prepare_sources.py" --package-dir "$base_dir/package" vllm-deps "$deps_environment"; then
    source "$deps_environment"
    rm -- "$deps_environment"
else
    rm -f -- "$deps_environment" "$deps_environment.part"
    fail 'vLLM 外部依赖准备失败；已完成的归档和源码会在下次运行时复用。'
fi

printf '\n[3/4] 从项目固定源码构建并验证 vLLM 环境（MAX_JOBS=%s）\n' "$MAX_JOBS"
# SDK 安装器再次校验固定提交并复用上述本地源码，不重置已有源码目录。
bash scripts/install.sh vllm
uv pip check --python .venv-vllm/bin/python
.venv-vllm/bin/python - <<'PY'
import torch
import vllm
import transformers
from transformers import AutoConfig
print('torch:', torch.__version__)
print('vLLM:', vllm.__version__)
print('transformers:', transformers.__version__)
print('CUDA:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('GPU 环境验证失败：CUDA 不可用，请检查 NVIDIA 驱动和 GPU 可见性。')
PY

if (( download_models )); then
    printf '\n[4/4] 下载识别权重和版面模型\n'
    "$bootstrap_dir/bin/python" -m pip install huggingface_hub
    "$bootstrap_dir/bin/hf" download openbmb/MiniCPM-OCR-1.0 --local-dir "$base_dir/models/MiniCPM-OCR-1.0"
    .venv-sdk-cpu/bin/python - "$base_dir/models/PP-DocLayoutV3_infer" <<'PY'
from pathlib import Path
import sys
from minicpmvocr.layouts.download import ensure_layout_model
print(ensure_layout_model(Path(sys.argv[1])))
PY
else
    printf '\n[4/4] 已跳过模型下载\n'
fi

printf '\n环境搭建完成。\nSDK 环境：%s/.venv-sdk-cpu\nvLLM 环境：%s/.venv-vllm\n' "$sdk_dir" "$sdk_dir"
