"""Local Safetensors loading with strict integrity checks."""
import hashlib
import json
from pathlib import Path
from safetensors.torch import load_file


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_config(path):
    # Hub snapshot files are links into blobs/. Relative paths belong to the
    # snapshot, not to the resolved config blob's directory.
    path = Path(path).expanduser().absolute()
    cfg = json.loads(path.read_text())
    if cfg.get('schema') != 3 or cfg.get('weight_format') != 'safetensors':
        raise ValueError('Expected CZUR Doc Safetensors configuration schema 3')
    root = path.parent.resolve()
    for entry in cfg['weights'].values():
        relative = Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.suffix != '.safetensors':
            raise ValueError('Weight must be a Safetensors file inside the model directory')
        # Validate the manifest path, then let file I/O follow its link. Hub
        # weight blobs live outside the snapshot and have extensionless names.
        weight = root/relative
        if sha256(weight) != entry['sha256']:
            raise ValueError(f'Weight fingerprint changed: {weight.name}')
        entry['path'] = str(weight)
    return cfg


def load_component(config, name, device='cpu'):
    if name == 'stage1':
        from .models.stage1 import Stage1
        cfg = config['models'][name]
        model = Stage1(cfg['uv_config'], cfg['model_config'])
    elif name == 'r1':
        from .models.stage2 import Stage2R1
        model = Stage2R1(config['models'][name]['model_config'])
    elif name == 'crop':
        from .models.crop import CropModel
        model = CropModel(config['models'][name])
    else:
        raise ValueError(f'Unknown model component: {name}')
    model.load_state_dict(load_file(config['weights'][name]['path'], device='cpu'), strict=True)
    model.eval().requires_grad_(False)
    if name == 'crop' and config['models'][name].get('fuse_for_inference', True):
        model.fuse()
    return model.to(device)
