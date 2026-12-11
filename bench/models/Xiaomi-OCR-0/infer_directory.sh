#!/usr/bin/env bash
# 使用官方 evaluation_pipeline，通过 vLLM 推理。
set -euo pipefail
trap 'printf "推理失败（第 %s 行），请检查上方日志。\n" "$LINENO" >&2' ERR
usage() {
    cat <<'HELP'
用法：bash infer_directory.sh 图片目录 输出根目录 [e2e|2stage]

递归扫描图片，生成 images.jsonl，调用官方 evaluation_pipeline。
Markdown 平铺写入 输出根目录/模式；图片 stem 必须唯一。
e2e 仅保存后处理 Markdown 到 输出根目录/e2e；已有非空结果会跳过。
环境变量（目录建议使用绝对路径）：
  XIAOMI_REPO_DIR  官方工程目录，默认脚本同级 Xiaomi-OCR-0
  OCR_VENV_DIR     vLLM 环境，默认脚本同级 .venv-vllm
  LAYOUT_VENV_DIR  PaddleX 环境，默认脚本同级 .venv-layout
  MODEL_PATH       默认脚本同级 weights
  GPU_DEVICES      默认 0；多卡用逗号分隔，官方每卡启动一个副本
  PORT             vLLM 起始端口，默认 26000
  GPU_MEM_UTIL     默认 0.8
  WORKERS          默认 8
  MAX_TOKENS       默认 16384
  REQUEST_TIMEOUT  默认 600 秒
  VLLM_USE_FLASHINFER_SAMPLER 默认 0，避免旧 CUDA Toolkit 下采样算子 JIT 编译失败
  LIMIT            可选，仅处理排序后的前 N 张图片
  LAYOUT_MODEL_DIR 可选，本地 PaddleX PP-DocLayoutV3 模型目录

请先运行 setup_env.sh；2stage 需运行 setup_env.sh --with-layout。
输出根目录必须在输入目录之外。旧 Transformers 结果请使用其他输出目录保留。
HELP
}
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
if (( $# < 2 || $# > 3 )); then usage >&2; exit 2; fi
mode="${3:-e2e}"
case "$mode" in e2e|2stage) ;; *) usage >&2; exit 2 ;; esac
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${XIAOMI_REPO_DIR:-$base_dir/Xiaomi-OCR-0}"
venv_dir="${OCR_VENV_DIR:-$base_dir/.venv-vllm}"
layout_venv="${LAYOUT_VENV_DIR:-$base_dir/.venv-layout}"
model_path="${MODEL_PATH:-$base_dir/weights}"
repo_dir="$(realpath -m -- "$repo_dir")"
venv_dir="$(realpath -m -- "$venv_dir")"
layout_venv="$(realpath -m -- "$layout_venv")"
[[ ! -e "$model_path" ]] || model_path="$(realpath -- "$model_path")"
[[ -x "$venv_dir/bin/python" && -x "$venv_dir/bin/vllm" ]] || { echo '缺少 vLLM 环境，请先运行 setup_env.sh。' >&2; exit 1; }
[[ -f "$repo_dir/evaluation_pipeline/e2e_img2md.py" ]] || { echo "缺少官方 evaluation_pipeline：$repo_dir" >&2; exit 1; }
if [[ "$mode" == 2stage && ! -x "$layout_venv/bin/python" ]]; then
    echo '缺少 PaddleX 环境，请运行 setup_env.sh --with-layout。' >&2; exit 1
fi
[[ -d "$1" ]] || { echo "图片目录不存在：$1" >&2; exit 1; }
input_dir="$(cd -- "$1" && pwd -P)"
mkdir -p -- "$2"
output_dir="$(cd -- "$2" && pwd -P)"
case "$output_dir/" in "$input_dir/"*) echo '输出目录必须位于输入目录之外。' >&2; exit 1 ;; esac
run_dir="$output_dir/$mode"
mkdir -p -- "$run_dir"
"$venv_dir/bin/python" - "$input_dir" "$run_dir/images.jsonl" "${LIMIT:-}" <<'PY'
import json
import sys
from pathlib import Path
root, target, limit = sys.argv[1:]
images = sorted(p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.bmp'})
if limit:
    if not limit.isdecimal() or int(limit) < 1:
        raise SystemExit('LIMIT 必须是正整数。')
    images = images[:int(limit)]
if not images:
    raise SystemExit('输入目录中没有图片。')
seen = {}
for p in images:
    if p.stem in seen:
        raise SystemExit(f'官方输出不支持同名图片：{seen[p.stem]} 和 {p}')
    seen[p.stem] = p
with open(target, 'w', encoding='utf-8') as f:
    for p in images:
        f.write(json.dumps({'images': [str(p)]}, ensure_ascii=False) + '\n')
print(f'图片数：{len(images)}；输入清单：{target}', flush=True)
PY
if [[ -n "${LAYOUT_MODEL_DIR:-}" ]]; then LAYOUT_MODEL_DIR="$(realpath -- "$LAYOUT_MODEL_DIR")"; fi
# FlashInfer 新版采样算子需要较新 nvcc；使用 vLLM 原生采样实现兼容 CUDA 12.4。
# 此变量会由官方流水线传递给启动的 vLLM 子进程。
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export PATH="$venv_dir/bin:$PATH"
cd -- "$repo_dir"
args=(--input-jsonl "$run_dir/images.jsonl" --output_dir "$run_dir"
    --model_path "$model_path" --served_model_name Xiaomi-OCR-0
    --port "${PORT:-26000}" --gpu_mem_util "${GPU_MEM_UTIL:-0.8}" --workers "${WORKERS:-8}"
    --presence_penalty 0.0 --repetition_penalty 1.0
    --max_tokens "${MAX_TOKENS:-16384}" --request_timeout "${REQUEST_TIMEOUT:-600}"
    --retry-repetitive --retry-presence-penalty 1.5
    --log_dir "$run_dir/logs" --start_server --stop_server)
if [[ "$mode" == e2e ]]; then
    "$venv_dir/bin/python" -m evaluation_pipeline.e2e_img2md "${args[@]}" --task document --gpu_devices "${GPU_DEVICES:-0}"
else
    layout_args=(--input_jsonl "$run_dir/images.jsonl" --output_jsonl "$run_dir/layout.jsonl"
        --gpu_ids "${GPU_DEVICES:-0}" --batch_size 8 --threshold 0.25)
    if [[ -n "${LAYOUT_MODEL_DIR:-}" ]]; then layout_args+=(--model_dir "$(realpath -- "$LAYOUT_MODEL_DIR")"); fi
    "$layout_venv/bin/python" -m evaluation_pipeline.layout_detect_paddlex "${layout_args[@]}"
    "$venv_dir/bin/python" -m evaluation_pipeline.twostage_img2md "${args[@]}" \
        --layout-jsonl "$run_dir/layout.jsonl" --vlm_gpus "${GPU_DEVICES:-0}" --temperature 0.0 --top_p 0.8
fi
printf '\n推理结束，评测结果目录：%s\n' "$run_dir"
