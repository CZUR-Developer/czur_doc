#!/usr/bin/env python3
"""递归推理目录图片；运行前须启动 8080 和 8081 两个模型服务。"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from oxr.config.settings import Settings, settings
from oxr.model.client import model_client
from oxr.model.layout_client import layout_client
from oxr.pipeline.orchestrator import process_document

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def atomic_write(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="待推理图片目录")
    parser.add_argument("output_dir", type=Path, help="Markdown、JSON 和日志输出目录")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="OXR 配置文件（默认 ./config.yaml）")
    parser.add_argument("--limit", type=int, default=0, help="最多处理图片数；0 表示全部")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有的 .md 和 .json 结果")
    parser.add_argument("--keep-header-footer", action="store_true", help="保留页眉页脚")
    return parser.parse_args()


async def main() -> int:
    args = arguments()
    root = args.input_dir.expanduser().resolve()
    dest = args.output_dir.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"输入目录不存在：{root}")
    if args.limit < 0:
        raise SystemExit("--limit 必须大于等于 0")
    if not config_path.is_file():
        raise SystemExit(f"配置文件不存在：{config_path}")
    images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"没有找到支持的图片：{root}")
    dest.mkdir(parents=True, exist_ok=True)

    config = Settings.load_from_yaml(str(config_path))
    for field in type(config).model_fields:
        setattr(settings, field, getattr(config, field))
    settings.pipeline.image_output_dir = str(dest / "assets")
    settings.validate_for_server()
    (dest / "config.json").write_text(settings.model_dump_json(indent=2), encoding="utf-8")

    failed = 0
    try:
        for index, image in enumerate(images, 1):
            target = dest / image.relative_to(root)
            md_path = target.with_name(target.name + ".md")
            json_path = target.with_name(target.name + ".json")
            if not args.overwrite and md_path.exists() and json_path.exists():
                print(f"[{index}/{len(images)}] 跳过已有结果：{image}", flush=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            record = {"image": str(image), "markdown": str(md_path)}
            try:
                result = await process_document(
                    image.read_bytes(), image.name, ["markdown", "json"],
                    keep_header_footer=args.keep_header_footer,
                )
                markdown = result["outputs"]["markdown"]
                if not isinstance(markdown, str):
                    raise TypeError("Markdown 返回值不是字符串")
                atomic_write(json_path, json.dumps(result, ensure_ascii=False, indent=2))
                atomic_write(md_path, markdown)
                record.update(status="ok", markdown_chars=len(markdown), metadata=result.get("metadata"))
            except Exception as exc:  # 单张失败不影响后续图片
                failed += 1
                record.update(status="error", error=f"{type(exc).__name__}: {exc}")
            record["seconds"] = round(time.monotonic() - started, 2)
            with (dest / "manifest.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{index}/{len(images)}] {record['status']}: {image}", flush=True)
    finally:
        await asyncio.gather(model_client.aclose(), layout_client.aclose())
    if failed:
        print(f"本轮 {failed} 张图片失败，详情见 {dest / 'manifest.jsonl'}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
