"""Prepare pinned source ZIPs and CUDA dependencies for setup_env.sh."""
import configparser
import json
import os
from pathlib import PurePosixPath
import re
import shlex
import tarfile
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


SOURCES = (
    ("vllm", "https://github.com/vllm-project/vllm.git",
     "fa3b9d1377219247060d3c8b49eae199c9e7e154"),
    ("transformers", "https://github.com/huggingface/transformers.git",
     "144ecf007b8b4f2910da104c84a79801db6985a6"),
)


def download(package, name, repository, commit):
    archive = package / f"{name}.zip"
    if archive.exists():
        print(f"保留已有归档：{archive}；如需重新下载，请先移开该文件。", flush=True)
        return
    # Keep both the checkout and incomplete ZIP in a temporary directory.
    with tempfile.TemporaryDirectory(prefix=f".{name}-download-", dir=package) as temporary:
        staging = Path(temporary)
        checkout = staging / name
        print(f"下载 {repository}@{commit}", flush=True)
        subprocess.run(["git", "init", str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "remote", "add", "origin", repository], check=True)
        subprocess.run([
            "git", "-C", str(checkout), "fetch", "--depth", "1", "origin", commit,
        ], check=True)
        subprocess.run([
            "git", "-C", str(checkout), "checkout", "--detach", commit,
        ], check=True)
        head = subprocess.check_output([
            "git", "-C", str(checkout), "rev-parse", "HEAD",
        ], text=True).strip()
        if head != commit:
            raise RuntimeError(f"{name} 提交不匹配：{head}，预期 {commit}")
        required = ("pyproject.toml", "requirements/common.txt") if name == "vllm" else (
            "pyproject.toml", "src/transformers/__init__.py",
        )
        for relative in required:
            if not (checkout / relative).is_file():
                raise RuntimeError(f"源码缺少文件：{checkout / relative}")
        partial = staging / f"{name}.zip"
        print(f"打包源码及 .git：{archive}", flush=True)
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(checkout.rglob("*")):
                bundle.write(path, path.relative_to(staging))
        # Publish without replacing an archive created by another process.
        archive.hardlink_to(partial)
    print(f"已完成：{archive}", flush=True)


PINS = (
    ("vllm-project/DeepGEMM", "5cdb145704ec4672ecf4b61441599521ce635df6", "deep_gemm/_C.py"),
    ("NVIDIA/cutlass", "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8", "include/cutlass/cutlass.h"),
    ("deepseek-ai/DeepJIT", "3732a3b9a0a2e5126396908a362ba5abdf043b2f", "include"),
)


def prepare(cache, repository, revision, required):
    name = repository.split("/")[-1]
    destination = cache / f"{name}-{revision}"
    if destination.exists():
        if not (destination / required).exists():
            raise SystemExit(f"已有源码不完整，请检查并移开后重试：{destination}")
        return destination
    archive = cache / f"{name}-{revision}.tar.gz"
    if not archive.exists():
        partial = archive.with_suffix(".gz.part")
        result = subprocess.run([
            "curl", "--http1.1", "--fail", "--location",
            "--retry", "5", "--retry-all-errors", "--retry-delay", "3",
            "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "120",
            f"https://codeload.github.com/{repository}/tar.gz/{revision}",
            "--output", str(partial),
        ])
        if result.returncode:
            raise SystemExit(
                f"下载 {repository}@{revision} 失败（curl 退出码 {result.returncode}）。"
                f"重新运行会重试；也可手动将完整归档放到 {archive}。"
                "未完成的 .part 文件不会作为源码使用。"
            )
        partial.rename(archive)
    with tempfile.TemporaryDirectory(prefix=".deepgemm-", dir=cache) as temporary:
        staging = Path(temporary)
        with tarfile.open(archive) as bundle:
            bundle.extractall(staging, filter="data")
        children = list(staging.iterdir())
        if len(children) != 1 or not (children[0] / required).exists():
            raise SystemExit(f"归档内容不完整或版本目录错误：{archive}")
        children[0].rename(destination)
    return destination


def prepare_deepgemm(cache):
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    root = prepare(cache, *PINS[0])
    for pin, relative in zip(PINS[1:], ("third-party/cutlass", "third-party/deep_jit")):
        source = prepare(cache, *pin)
        target = root / relative
        if target.is_symlink():
            if target.resolve() != source:
                raise SystemExit(f"已有子模块链接不匹配：{target}")
        else:
            if target.exists():
                # GitHub archives contain empty directories at gitlink paths.
                target.rmdir()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=True)
    print(f"DeepGEMM 和固定提交子模块已就绪：{root}", flush=True)


DEPENDENCIES = (
    ("DEEPSELECT_SRC_DIR", "vllm-project/DeepSelect", "d96d33afe1fab0d6066da49cdc91e64c2bee65ea"),
    ("FMHA_SM100_SRC_DIR", "vllm-project/MSA", "25c144700f727b638067e98066a60507081b63ad"),
    ("FLASH_MLA_SRC_DIR", "vllm-project/FlashMLA", "e2afa5fd8c220fbd05fe03fc24c9d5e64c24641b"),
    ("FLASH_KDA_SRC_DIR", "vllm-project/FlashKDA", "17a037d98da546deb4591e967cf961a43c034d8b"),
    ("QUTLASS_SRC_DIR", "IST-DASLab/qutlass", "e74319e3405ce6d71965732880f5dc1f52371f64"),
    ("TML_FA4_SRC_DIR", "vllm-project/tml-fa4", "75765e76a9c2c012c1f6ecd64577eb646eb4d303"),
    ("VLLM_FLASH_ATTN_SRC_DIR", "vllm-project/flash-attention", "b273a02621d3c94bc747df67204f591b67f38fae"),
)


def github_repository(url, parent):
    if url.startswith("../"):
        import posixpath
        url = "https://github.com/" + posixpath.normpath(parent + "/" + url)
    match = re.fullmatch(r"(?:https://github.com/|git@github.com:)([\w.-]+/[\w.-]+?)(?:\.git)?/?", url)
    if not match:
        raise SystemExit(f"不支持的子模块 URL：{url}")
    return match[1]


def gitlinks(cache, repository, revision):
    metadata = cache / (repository.replace("/", "--") + "-" + revision + "-tree.json")
    if not metadata.exists():
        partial = metadata.with_suffix(".part")
        subprocess.run([
            "curl", "--http1.1", "--fail", "--location", "--retry", "5",
            "--retry-all-errors", "--retry-delay", "3", "--connect-timeout", "20",
            f"https://api.github.com/repos/{repository}/git/trees/{revision}?recursive=1",
            "--output", str(partial),
        ], check=True)
        data = json.loads(partial.read_text())
        if data.get("truncated") or "tree" not in data:
            raise SystemExit(f"无法完整读取子模块提交：{repository}@{revision}")
        partial.rename(metadata)
    data = json.loads(metadata.read_text())
    return {item["path"]: item["sha"] for item in data["tree"] if item["mode"] == "160000"}


def populate(cache, repository, revision, ancestry=()):
    identity = (repository.lower(), revision)
    if identity in ancestry:
        raise SystemExit(f"检测到循环子模块：{repository}")
    root = prepare(cache, repository, revision, ".")
    modules = root / ".gitmodules"
    if modules.is_file():
        config = configparser.ConfigParser(interpolation=None)
        config.read(modules)
        links = gitlinks(cache, repository, revision)
        for section in config.sections():
            relative = config[section]["path"].strip().strip('"')
            parts = PurePosixPath(relative)
            if parts.is_absolute() or ".." in parts.parts or "\\" in relative:
                raise SystemExit(f"不安全的子模块路径：{relative}")
            if relative not in links:
                raise SystemExit(f"缺少子模块的固定提交：{repository}/{relative}")
            child_repo = github_repository(config[section]["url"].strip().strip('"'), repository)
            child = populate(cache, child_repo, links[relative], ancestry + (identity,))
            target = root / relative
            if target.is_symlink():
                if target.resolve() != child.resolve():
                    raise SystemExit(f"已有子模块链接不匹配：{target}")
            else:
                if target.exists():
                    target.rmdir()  # Never replace a nonempty user directory.
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(child, target_is_directory=True)
    return root


def prepare_vllm_deps(cache, output):
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    exports = []
    for variable, repository, revision in DEPENDENCIES:
        if os.environ.get(variable):
            root = Path(os.environ[variable]).resolve()
            if not root.is_dir():
                raise SystemExit(f"{variable} 目录不存在：{root}")
        else:
            print(f"准备 {repository}@{revision} 及其子模块", flush=True)
            root = populate(cache, repository, revision)
        exports.append(f"export {variable}={shlex.quote(str(root))}\n")
    output = Path(output)
    partial = output.with_suffix(".part")
    partial.write_text("".join(exports))
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description="准备 MiniCPM-OCR 固定版本源码和 CUDA 依赖。")
    parser.add_argument("--package-dir", type=Path,
                        default=Path(__file__).resolve().parent / "package",
                        help="下载及源码缓存目录（默认脚本同级 package/）")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sources", help="下载包含 .git 的 vllm.zip 和 transformers.zip")
    commands.add_parser("deepgemm", help="准备 DeepGEMM、CUTLASS 和 DeepJIT")
    deps_parser = commands.add_parser("vllm-deps", help="递归准备其余 CUDA 依赖及子模块")
    deps_parser.add_argument("output", type=Path, help="输出供 Bash 加载的环境变量文件")
    args = parser.parse_args()
    executable = "git" if args.command == "sources" else "curl"
    if not shutil.which(executable):
        parser.error(f"缺少命令：{executable}")
    cache = args.package_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    try:
        if args.command == "sources":
            for source in SOURCES:
                download(cache, *source)
        elif args.command == "deepgemm":
            prepare_deepgemm(cache)
        else:
            prepare_vllm_deps(cache, args.output)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"依赖准备失败：{exc}\n已完成的缓存会保留，可重新运行重试。\n")


if __name__ == "__main__":
    main()
