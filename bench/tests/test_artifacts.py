"""Checks for the portable public model bundle."""
import json
from pathlib import Path

from PIL import Image
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]


def test_configuration_contains_only_inference_fields():
    cfg = json.loads((ROOT/'config.json').read_text())
    assert set(cfg) == {'version', 'schema', 'weight_format', 'blur_uv', 'classification', 'models', 'weights'}
    assert cfg['version'] == '0.1.0'
    assert set(cfg['classification']) == {'labels', 'class_to_mode'}
    assert set(cfg['models']['stage1']) == {'model_config', 'uv_config'}
    assert set(cfg['models']['stage1']['model_config']) == {'shared_widths', 'shared_mid'}
    for entry in cfg['weights'].values():
        assert set(entry) == {'path', 'sha256'}
        assert not Path(entry['path']).is_absolute()


def test_weights_have_no_optional_metadata_and_keep_fp32():
    for p in (ROOT/'weights').glob('*.safetensors'):
        with safe_open(p, framework='pt') as f:
            assert not f.metadata()
            for key in f.keys():
                assert f.get_slice(key).get_dtype() in {'F32', 'I64'}


def test_example_images_have_no_exif_or_comments():
    for p in (ROOT/'data').glob('*.jpg'):
        with Image.open(p) as im:
            assert not im.getexif()
            assert not {'comment', 'xmp', 'icc_profile'}.intersection(im.info)
