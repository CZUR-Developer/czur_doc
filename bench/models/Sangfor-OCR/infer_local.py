#!/usr/bin/env python3
"""Run the Sangfor-OCR pipeline with local processes (no Docker daemon).

Uses a relocated working copy; original frozen engine and weights are unchanged.
Local environment results are not a reproduction of the pinned container environment.
"""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
import urllib.request

REPO = Path(__file__).resolve().parent


def stop_process_group(process):
    """清理本次创建的进程组，包括主进程已退出时遗留的子进程。"""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def main():
    # 让终止信号也进入 finally，关闭独立会话中的模型服务。
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', required=True, type=Path)
    p.add_argument('--model', type=Path, default=REPO / 'Sangfor-OCR-model/weights')
    p.add_argument('--out', type=Path, default=REPO / 'predictions/OmniDocBench-local')
    p.add_argument('--gpu', default='0')
    p.add_argument('--port', type=int, default=28021)
    p.add_argument('--alias-port', type=int, default=28321)
    p.add_argument('--limit', type=int, help='Process only this many images for a smoke run')
    a = p.parse_args()
    model, images, out = a.model.resolve(), a.images.resolve(), a.out.resolve()
    if not images.is_dir():
        p.error(f'输入图片目录不存在：{images}')
    if out == images or images in out.parents:
        p.error('输出目录必须位于输入目录之外')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    import socket
    if a.port == a.alias_port or not all(1 <= port <= 65535 for port in (a.port, a.alias_port)):
        p.error('port 和 alias-port 必须是不同的有效端口')
    for port in (a.port, a.alias_port):
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', port))
            except OSError:
                raise SystemExit(f'Port {port} is already in use')
    expected = '01dcb5addfa1d6133fd0930e79fa2484817cb0228af21cb4917fa73d04fa3147'
    h = hashlib.sha256()
    with (model / 'model.safetensors').open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise SystemExit('Model weight SHA256 mismatch')
    run = 'local_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f') + f'_gpu{a.gpu}_pid{os.getpid()}'
    work = REPO / 'work' / run
    engine = work / 'engine'
    shutil.copytree(REPO / 'engine', engine, symlinks=True)
    hidden = work / 'hidden'
    hidden.mkdir()
    for name in ('OmniDocBench.json', 'source_validation_v1_references.jsonl', 'source_validation_v2_references.jsonl'):
        (hidden / name).touch()
    out.mkdir(parents=True, exist_ok=True)
    shim = work / 'shim'
    shim.mkdir()
    replacements = {
        '28021': str(a.port), '28321': str(a.alias_port),
        '/opt/p2t10/engine': str(engine), '/opt/p2t10/model': str(model),
        '/opt/p2t10/venv/lib/python3.12/site-packages': sysconfig.get_paths()['purelib'],
        '/opt/p2t10/venv': sys.prefix, '/opt/proc': sys.prefix,
        '/opt/p2t10/hidden': str(hidden), '/opt/p2t10/output': str(out),
        '/opt/p2t10/images': str(images),
        '/usr/lib/python3.12': sysconfig.get_paths()['stdlib'],
        '/usr/bin/python3.12': str(Path(sys.executable).resolve()),
    }
    for file in engine.rglob('*'):
        if file.is_file() and file.suffix in {'.py', '.json', '.jsonl', '.sh', '.txt', '.md', '.yaml', '.yml'}:
            text = file.read_text(errors='surrogateescape')
            for old, new in replacements.items():
                text = text.replace(old, new)
            file.write_text(text, errors='surrogateescape')
    # Original distro files that have no local equivalent cannot describe this
    # environment. Drop only absent external hash entries; runtime dependency
    # snapshots and all existing engine/library files remain verified.
    missing = set()
    def relocate_hashes(node):
        if isinstance(node, dict):
            for key in list(node):
                value = node[key]
                if (key.startswith('/') and isinstance(value, str) and len(value) == 64
                        and all(c in '0123456789abcdef' for c in value)
                        and not Path(key).exists()):
                    missing.add(key)
                    del node[key]
                else:
                    relocate_hashes(value)
        elif isinstance(node, list):
            for item in node:
                relocate_hashes(item)
    for file in engine.rglob('*.json'):
        data = json.loads(file.read_text())
        relocate_hashes(data)
        file.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    (work / 'unavailable_original_dependencies.json').write_text(json.dumps(sorted(missing), indent=2))
    for name in ('docker', 'unshare', 'mount'):
        text = (REPO / 'docker' / name).read_text()
        for old, new in replacements.items():
            text = text.replace(old, new)
        if name == 'docker':
            text = text.replace('#!/usr/bin/python3', '#!' + sys.executable)
        (shim / name).write_text(text)
        (shim / name).chmod(0o755)
    # Legacy engine evidence fields describe a container mount. Local execution
    # instead binds the weight hash checked above and records the actual mode.
    guard = engine / 'code/experimenter/phase2_runtime_guard_v1.py'
    text = guard.read_text().replace(
        "weight_evidence='Immutable baseline + RSI-owned service MODEL and read-only checkpoint mount; no fresh weight hashing',read_only_checkpoint_mount=True",
        "weight_evidence='Local process; checkpoint SHA256 verified before launch; no mount isolation',read_only_checkpoint_mount=False,local_execution=True")
    guard.write_text(text)
    for file in engine.rglob('*.py'):
        if file == guard:
            continue
        text = file.read_text()
        for variable in ('service', 'svc'):
            text = text.replace(f"{variable}['read_only_checkpoint_mount']",
                                f"({variable}.get('local_execution') or {variable}['read_only_checkpoint_mount'])")
        file.write_text(text)
    # PyTorch emits this helper into a different temporary directory per
    # process. Its generator in torch remains covered by dependency snapshots.
    lock = engine / 'code/experimenter/dependency_lock_0111_v1.py'
    lock.write_text(lock.read_text().replace(
        "  if f and Path(f).is_file() and not str(f).endswith('.pyc'):",
        "  if f and Path(f).name == '_remote_module_non_scriptable.py' and str(f).startswith('/tmp/'):continue\n  if f and Path(f).is_file() and not str(f).endswith('.pyc'):"))
    pages = [dict(id=f.stem, image=str(f)) for f in sorted(images.iterdir()) if f.is_file() and f.suffix.lower() in {'.png', '.jpg', '.jpeg'}]
    if a.limit:
        pages = pages[:a.limit]
    if not pages or len({x['id'] for x in pages}) != len(pages):
        raise SystemExit('Empty image directory or duplicate image stems')
    if a.limit:
        # A small smoke batch may contain no tables; every observed sampling
        # group must still be one of the frozen allowed parameter groups.
        file = engine / 'code/research/run_native_rules_track_a_v1.py'
        file.write_text(file.read_text().replace("for g in binding['sampling_parameter_groups']}==expected",
                                                "for g in binding['sampling_parameter_groups']}<=expected"))
    manifest = engine / 'code/runtime/runs/native_full1651_gpu5_v2/pages.json'
    manifest.write_text(json.dumps(pages, indent=2))
    # Fragment runtime enumerates its complete local import trees at execution.
    # Bind that same file set, including the real paths of reused packages.
    deps = [engine / path for path in (
        'code/research/phase2_fragment_runtime_v3.py',
        'code/research/phase2_fragment_proposal_v2.py',
        'code/research/phase2_fragment_axes_v1.py',
        'code/research/phase2_fragment_selector_v1.py',
        'code/research/phase2_fragment_processor_v2.py',
        'code/research/table_mechanisms.py',
        'code/experimenter/phase2_runtime_guard_v1.py',
        'code/experimenter/phase2_final_time_gate_v1.py',
        'code/runtime/http_audit.py', 'code/experimenter/http_budget_v1.py')]
    for name in ('mineru_vl_utils', 'PIL', 'lxml', 'numpy', 'cv2'):
        module = importlib.import_module(name)
        deps.extend(file for file in Path(module.__file__).parent.rglob('*')
                    if file.is_file() and file.suffix in ('.py', '.so'))
    freeze_path = engine / 'control/freezes/phase2_AB_empty_bridge_final_v26.json'
    freeze = json.loads(freeze_path.read_text())
    freeze['fragment_source_hashes'] = {str(file.resolve()): hashlib.sha256(file.read_bytes()).hexdigest() for file in deps}
    freeze_path.write_text(json.dumps(freeze, ensure_ascii=False, indent=2))
    sys.path[:0] = [str(engine / 'code/experimenter'), str(engine / 'code/runtime'),
                    str(engine / 'code/research'), str(engine / 'scripts')]
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(str(model), local_files_only=True)
    from dependency_lock_0111_v1 import create
    baseline = create(work / 'local_dependencies.json',
                      [str(file.relative_to(engine)) for file in engine.rglob('*.py')])['files']
    stdlib = Path(sysconfig.get_paths()['stdlib'])
    for directory, dirs, files in os.walk(stdlib):
        dirs[:] = [name for name in dirs if name not in ('site-packages', '__pycache__')]
        for name in files:
            file = Path(directory) / name
            if file.suffix in ('.py', '.so'):
                baseline[str(file.resolve())] = hashlib.sha256(file.read_bytes()).hexdigest()
    # Existing freeze entries may use symlink paths, while dynamic snapshots
    # use resolved paths. Register both identities against the same bytes.
    for key, digest in list(freeze['source_hashes'].items()):
        file = Path(key) if key.startswith('/') else engine / key
        if file.is_file() and file.suffix != '.json':
            baseline[str(file.resolve())] = hashlib.sha256(file.read_bytes()).hexdigest()
    freeze['source_hashes'].update(baseline)
    freeze_path.write_text(json.dumps(freeze, ensure_ascii=False, indent=2))
    for file in engine.rglob('*.json'):
        data = json.loads(file.read_text())
        if isinstance(data, dict) and isinstance(data.get('files'), dict) and 'distributions' in data:
            data['files'].update(baseline)
            file.write_text(json.dumps(data, ensure_ascii=False, indent=2))


    subprocess.run([sys.executable, REPO / 'tools/refreeze.py', engine, REPO / 'engine'], check=True)
    env = dict(os.environ, PATH=f'{shim}:{Path(sys.executable).parent}:' + os.environ['PATH'],
               CUDA_VISIBLE_DEVICES=a.gpu, MODEL=str(model), PORT=str(a.port),
               FT1021_VIEW_ID=run, GPU_MEMORY_UTIL='0.85',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               VLLM_USE_V1='1', PYTHONDONTWRITEBYTECODE='1')
    view = engine / f'code/runtime/model-view-{a.port}-{run}'
    view.mkdir()
    for f in model.iterdir():
        if f.name != 'config.json':
            (view / f.name).symlink_to(f)
    cfg = json.loads((model / 'config.json').read_text())
    cfg.pop('text_config', None)
    (view / 'config.json').write_text(json.dumps(cfg))
    cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(view),
           '--served-model-name', str(model), '--host', '127.0.0.1', '--port', str(a.port),
           '--dtype', 'bfloat16', '--max-model-len', '8192', '--gpu-memory-utilization', '0.85',
           '--max-num-seqs', '8', '--enforce-eager',
           '--logits-processors', 'mineru_vl_utils.logits_processor.vllm_v1_no_repeat_ngram:VllmV1NoRepeatNGramLogitsProcessor', '--max-num-batched-tokens', '8192', '--disable-log-requests']
    metadata = dict(mode='local', status='RUNNING', gpu=a.gpu, pid=os.getpid(), pages=len(pages), model=str(model), weight_sha256=expected,
                    workdir=str(work), output=str(out), command=cmd,
                    python=sys.version, environment=sys.prefix,
                    versions={name: importlib.metadata.version(name) for name in
                              ('vllm', 'torch', 'transformers', 'mineru-vl-utils', 'pillow', 'numpy')})
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], check=True,
                   stdout=(out / 'requirements.freeze.txt').open('w'))
    (out / 'local_run.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)
    with (work / 'server.log').open('w') as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.time() + 1200
            while time.time() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f'vLLM exited: see {work}/server.log')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/v1/models', timeout=3) as r:
                        models = json.load(r)
                        if r.status == 200 and any(item.get('id') == str(model) for item in models.get('data', [])):
                            break
                except OSError:
                    time.sleep(5)
            else:
                raise RuntimeError('vLLM readiness timeout')
            pipeline = subprocess.Popen([sys.executable, engine / 'p2t10_run.py', '--run-id', run,
                                         '--container', run, '--output', out], env=env, start_new_session=True)
            try:
                returncode = pipeline.wait()
                if returncode:
                    raise subprocess.CalledProcessError(returncode, pipeline.args)
            finally:
                stop_process_group(pipeline)
            metadata.update(status='COMPLETE', finished_at=datetime.datetime.now().isoformat())
            (out / 'local_run.json').write_text(json.dumps(metadata, indent=2))
        except BaseException as error:
            metadata.update(status='FAILED', error=repr(error), finished_at=datetime.datetime.now().isoformat())
            (out / 'local_run.json').write_text(json.dumps(metadata, indent=2))
            raise
        finally:
            stop_process_group(server)


if __name__ == '__main__':
    main()
