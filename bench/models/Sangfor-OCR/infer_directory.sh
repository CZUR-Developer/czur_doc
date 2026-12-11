#!/usr/bin/env bash
# infer_local.py 自动启动 vLLM、等待就绪，并在退出时停止服务。
set -euo pipefail

usage() {
    cat <<'HELP'
用法：bash infer_directory.sh INPUT_DIR OUTPUT_DIR [选项]

  bash infer_directory.sh /data/images /data/results --limit 1
  bash infer_directory.sh /data/images /data/results --gpu 0

选项透传给 infer_local.py：
  --limit N          仅处理按文件名排序后的前 N 张（正整数；省略则全部）
  --gpu ID           vLLM 使用的 GPU，默认 0
  --model DIR        模型权重目录，默认 Sangfor-OCR-model/weights
  --port PORT        vLLM 服务端口，默认 28021
  --alias-port PORT  处理流程别名端口，默认 28321

环境变量：OCR_PYTHON 指定推理解释器，默认脚本目录/.venv-sangfor/bin/python。
处理输入目录当前层的 png/jpg/jpeg，不递归子目录。
同目录图片去掉扩展名后必须唯一；输出目录须位于输入目录之外。
脚本先启动 vLLM，再执行完整后处理；完成、失败或中断后停止本次服务。
端口已占用时报错，不停止已有服务。重复运行会重新推理，建议使用新输出目录。
服务日志：work/local_*/server.log；本次具体位置见 OUTPUT_DIR/local_run.json。
HELP
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
if (($# < 2)); then usage >&2; exit 2; fi
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${OCR_PYTHON:-$base_dir/.venv-sangfor/bin/python}"
command -v "$python_bin" >/dev/null || {
    echo '找不到推理 Python，请先运行 setup_env.sh 或通过 OCR_PYTHON 指定环境。' >&2
    exit 1
}
input_dir="$1"
output_dir="$2"
shift 2
# exec 使中断及终止信号直接交给 Python 的服务清理逻辑处理。
exec "$python_bin" "$base_dir/infer_local.py" \
    --images "$input_dir" --out "$output_dir" "$@"
