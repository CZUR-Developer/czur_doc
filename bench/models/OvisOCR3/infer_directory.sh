#!/usr/bin/env bash
# 激活 OvisOCR3 环境，运行批量推理并保留完整日志。
set -euo pipefail

usage() {
    cat <<'HELP'
用法：bash infer_directory.sh [INPUT_DIR [OUTPUT_DIR]] [batch_infer.py 选项]

默认输入：脚本目录下 ../../data/Wild_OmniDocBench/wild_omnidocbench
默认输出：脚本目录下 results
示例：
  bash infer_directory.sh
  bash infer_directory.sh /data/images /data/results --batch-size 1

环境变量：
  VENV_DIR  虚拟环境目录（默认脚本目录下 .venv-ovisocr3）
  LOG_FILE  日志文件（默认脚本目录下 ovisocr3-infer.log，每次覆盖）
相对输入、输出及环境变量路径按调用时的工作目录解析。
HELP
}

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    usage
    exit 0
fi

base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_dir="${VENV_DIR:-$base_dir/.venv-ovisocr3}"
log_file="${LOG_FILE:-$base_dir/ovisocr3-infer.log}"
input_dir="${1:-$base_dir/../../data/Wild_OmniDocBench/wild_omnidocbench}"
output_dir="${2:-$base_dir/results}"
if (($#)); then shift; fi
if (($#)); then shift; fi

[[ -f "$venv_dir/bin/activate" && -x "$venv_dir/bin/python" ]] || {
    printf '找不到虚拟环境：%s；请先运行 setup_env.sh。\n' "$venv_dir" >&2
    exit 1
}
source "$venv_dir/bin/activate"
# pip 安装的 CUDA 13.0 编译器位于包目录，不一定提供 bin/nvcc 入口。
cuda_package_dir="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13"
if [[ -x "$cuda_package_dir/bin/nvcc" ]]; then
    export CUDA_HOME="$cuda_package_dir"
    export PATH="$CUDA_HOME/bin:$PATH"
    # pip 的运行时仅提供带版本号的库，补充 JIT 链接时使用的名称。
    if [[ -f "$CUDA_HOME/lib/libcudart.so.13" ]]; then
        cuda_link_dir="$venv_dir/.cuda-link"
        mkdir -p -- "$cuda_link_dir"
        ln -sfn -- "$CUDA_HOME/lib/libcudart.so.13" "$cuda_link_dir/libcudart.so"
        export LIBRARY_PATH="$cuda_link_dir:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    fi
fi
printf 'Python：%s\n' "$(command -v python)"
command -v ninja >/dev/null || {
    printf '找不到 ninja；请在当前虚拟环境中执行：python -m pip install ninja\n' >&2
    exit 1
}
printf 'ninja：%s\n' "$(command -v ninja)"
ninja --version

mkdir -p -- "$(dirname -- "$log_file")"
printf '推理日志：%s\n' "$log_file"
python "$base_dir/batch_infer.py" \
    --input "$input_dir" --output "$output_dir" "$@" \
    2>&1 | tee "$log_file"
