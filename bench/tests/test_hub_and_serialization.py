"""Artifact loading, serialization and Hub interface checks."""
import json
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import pytest
import torch

from czur_doc import DocumentPipeline
from czur_doc.weights import read_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def pipeline():
    return DocumentPipeline.from_pretrained(ROOT, local_files_only=True, threads=4, device='cpu')


def test_hub_arguments_reach_snapshot_download(monkeypatch):
    import huggingface_hub.hub_mixin as mixin
    import czur_doc.pipeline as module
    captured = {}

    def snapshot(model_id, **kwargs):
        captured.update(model_id=model_id, **kwargs)
        return str(ROOT)

    monkeypatch.setattr(mixin, 'hf_hub_download', lambda *a, **kw: str(ROOT/'config.json'))
    monkeypatch.setattr(module, 'snapshot_download', snapshot)
    p = DocumentPipeline.from_pretrained('example/czur-doc', revision='fixed-revision',
                                         local_files_only=True, cache_dir='/tmp/czur-test-cache')
    assert p.config['weight_format'] == 'safetensors'
    assert captured['revision'] == 'fixed-revision'
    assert captured['local_files_only'] is True
    assert captured['cache_dir'] == '/tmp/czur-test-cache'


def test_save_reload_and_infer_without_pickle(pipeline, tmp_path):
    export = tmp_path/'export'
    pipeline.save_pretrained(export)
    assert (export/'LICENSE').is_file()
    assert (export/'LICENSES/AGPL-3.0.txt').is_file()
    manifest = json.loads((export/'config.json').read_text())
    assert all(not Path(x['path']).is_absolute() for x in manifest['weights'].values())
    image = np.zeros((65, 97, 3), np.uint8)
    image[..., 0] = np.arange(97, dtype=np.uint8)[None]
    src = tmp_path/'input.png'
    cv2.imwrite(str(src), image)
    # Actual detection + Stage1 + five filters; pickle access must fail.
    with patch.object(torch, 'load', side_effect=AssertionError('pickle load forbidden')):
        p = DocumentPipeline.from_pretrained(export, local_files_only=True, threads=4, device='cpu')
        report = p.process(src, tmp_path/'all', max_side=64, visualize=True,
                           modes=('original', 'enhance', 'certificate', 'background', 'photo'))
        assert not report['errors']
        cached = p._models
        report = p.process(src, tmp_path/'none', max_side=64, modes=('none',), visualize=True)
        assert p._models is cached
        assert not report['errors']
    result = json.loads((tmp_path/'none/input.png.result/result.json').read_text())
    assert result['stage2_skipped'] is True
    assert set(report) == {'schema', 'device', 'precision', 'modes', 'results', 'errors', 'final', 'images'}
    assert result['input'] == 'input.png'
    assert all(not Path(x['directory']).is_absolute() for x in report['results'])
    assert set(result) == {
        'input', 'source_hw', 'crop_hw', 'output_hw', 'crop_status', 'crop_confidence',
        'corners_xy', 'crop_box_xyxy', 'original_to_crop_homography', 'uv', 'sampling',
        'border', 'out_of_source_pixels', 'mask_nonzero_pixels', 'use_finger_mask',
        'mask_source', 'classification', 'filters', 'stage2_skipped', 'final_file',
        'timings', 'total_seconds',
    }
    original_result = json.loads((tmp_path/'all/input.png.result/result.json').read_text())
    assert result['corners_xy'] == original_result['corners_xy']
    assert (tmp_path/'none/input.png.result/crop.jpg').read_bytes() == (tmp_path/'all/input.png.result/crop.jpg').read_bytes()


def test_modified_weights_are_rejected(tmp_path):
    cfg = json.loads((ROOT/'config.json').read_text())
    weight = tmp_path/'weights'/'stage1.safetensors'
    weight.parent.mkdir()
    weight.write_bytes(b'not the released model')
    cfg['weights'] = {'stage1': cfg['weights']['stage1']}
    (tmp_path/'config.json').write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='fingerprint changed'):
        read_config(tmp_path/'config.json')


@pytest.fixture
def hub_snapshot(tmp_path):
    """Reproduce the Hub's extensionless blobs and relative snapshot symlinks."""
    import hashlib
    from safetensors.torch import save

    blobs = tmp_path/'hub/model/blobs'
    snapshot = tmp_path/'hub/model/snapshots/fixed-revision'
    blobs.mkdir(parents=True)
    (snapshot/'weights').mkdir(parents=True)
    payload = save({'tensor': torch.zeros(1)})
    digest = hashlib.sha256(payload).hexdigest()
    blob = blobs/digest
    blob.write_bytes(payload)
    cfg = json.loads((ROOT/'config.json').read_text())
    for entry in cfg['weights'].values():
        entry['sha256'] = digest
        (snapshot/entry['path']).symlink_to('../../../blobs/'+digest)
    config_payload = json.dumps(cfg).encode()
    config_digest = hashlib.sha256(config_payload).hexdigest()
    (blobs/config_digest).write_bytes(config_payload)
    (snapshot/'config.json').symlink_to('../../blobs/'+config_digest)
    return snapshot


def test_hub_snapshot_load_and_export_preserve_logical_paths(hub_snapshot, tmp_path, monkeypatch):
    import czur_doc.pipeline as module
    import huggingface_hub.hub_mixin as mixin

    monkeypatch.setattr(mixin, 'hf_hub_download', lambda *args, **kwargs: str(hub_snapshot/'config.json'))
    monkeypatch.setattr(module, 'snapshot_download', lambda *args, **kwargs: str(hub_snapshot))
    pipeline = DocumentPipeline.from_pretrained('example/private-model', local_files_only=True,
                                               token=True, device='cpu')
    for entry in pipeline.config['weights'].values():
        path = Path(entry['path'])
        assert path.parent == hub_snapshot/'weights'
        assert path.suffix == '.safetensors'
        assert path.is_symlink() and path.resolve().suffix == ''
    export = tmp_path/'export'
    pipeline.save_pretrained(export)
    reloaded = read_config(export/'config.json')
    assert set(reloaded['weights']) == {'stage1', 'r1', 'crop'}
    assert {Path(v['path']).name for v in reloaded['weights'].values()} == {
        'stage1.safetensors', 'stage2.safetensors', 'crop.safetensors',
    }


def test_modified_hub_weight_blob_is_rejected(hub_snapshot):
    (hub_snapshot/'weights/stage1.safetensors').resolve().write_bytes(b'tampered')
    with pytest.raises(ValueError, match='fingerprint changed'):
        read_config(hub_snapshot/'config.json')


@pytest.mark.parametrize('path', ['../outside.safetensors', '/tmp/outside.safetensors',
                                 'weights/../../outside.safetensors', 'weights/model.pt'])
def test_manifest_still_rejects_path_escape_and_other_formats(tmp_path, path):
    config = {'schema': 3, 'weight_format': 'safetensors',
              'weights': {'stage1': {'path': path, 'sha256': 'unused'}}}
    manifest = tmp_path/'config.json'
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='inside the model directory'):
        read_config(manifest)
