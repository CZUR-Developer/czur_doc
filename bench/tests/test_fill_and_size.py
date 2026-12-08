"""Border choices and full-resolution image handling."""
import inspect

import cv2
import numpy as np
import pytest

from czur_doc import DocumentPipeline
from czur_doc.cli import validate_options
from czur_doc.crop_geometry import crop_size, perspective_sample
from czur_doc.geometry import limited_hw, rectify_heads
from czur_doc.sampling import remap, _remap_large


@pytest.mark.parametrize('fill', ['white', 'black', 'shadow', 'replicate'])
def test_fill_preserves_real_pixels_and_fills_only_outside_original(fill):
    source = np.full((6, 8, 3), .4, np.float32)
    source[:, 0] = [.1, .2, .3]
    y, x = np.mgrid[:6, :8]
    uv = np.stack(((x+.5)*2/8-1, (y+.5)*2/6-1), -1).astype(np.float32)
    uv[..., 0] -= .5
    result = rectify_heads(source, uv, np.full((512, 512, 3), .6, np.float32),
                           np.ones((512, 512), np.float32), (6, 8), (6, 8),
                           np.eye(3), blur=False, fill=fill)
    outside = result['outside']
    assert outside.any() and (~outside).any()
    if fill == 'replicate':
        np.testing.assert_allclose(result['filled'][outside],
                                  np.broadcast_to([.1, .2, .3], (outside.sum(), 3)))
    else:
        expected = {'white': 1., 'black': 0., 'shadow': .6}[fill]
        np.testing.assert_allclose(result['filled'][outside], expected)
    np.testing.assert_array_equal(result['filled'][~outside], result['raw'][~outside])


def test_full_resolution_defaults_and_optional_size_limit():
    assert inspect.signature(DocumentPipeline).parameters['device'].default == 'cuda'
    defaults = inspect.signature(DocumentPipeline.process).parameters
    assert defaults['max_side'].default is None
    assert defaults['fill'].default == 'white'
    assert defaults['use_finger_mask'].default is False
    assert defaults['modes'].default == ('auto',)
    assert defaults['output'].default is None
    assert defaults['visualize'].default is False
    assert defaults['return_images'].default is True
    for side in (None, 0, 4096, 50000):
        validate_options(['auto'], side, 4, 'keep')
    assert limited_hw((8000, 12000)) == (8000, 12000)
    assert limited_hw((8000, 12000), 0) == (8000, 12000)
    assert limited_hw((8000, 12000), 6000) == (4000, 6000)
    assert limited_hw((100, 200), 6000) == (100, 200)
    assert max(crop_size([[0, 0], [20000, 0], [20000, 64], [0, 64]])) == 20000
    with pytest.raises(ValueError):
        validate_options(['auto'], -1, 4, 'keep')
    with pytest.raises(ValueError):
        validate_options(['auto'], None, 4, 'keep', 'unsupported')


@pytest.mark.parametrize('border', [cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT_101])
@pytest.mark.parametrize('dtype', [np.float32, np.uint8])
def test_large_image_sampler_matches_opencv(border, dtype):
    rng = np.random.default_rng(31)
    image = rng.integers(0, 256, (12, 17, 3)).astype(dtype)
    x = rng.uniform(-20, 30, (11, 19)).astype(np.float32)
    y = rng.uniform(-15, 25, (11, 19)).astype(np.float32)
    expected = cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=border)
    actual = _remap_large(image, x, y, border)
    np.testing.assert_allclose(actual, expected, atol=3e-5 if dtype == np.float32 else 0)


def test_sampling_and_crop_past_opencv_dimension_limit():
    image = np.arange(2*40001*3, dtype=np.uint8).reshape(2, 40001, 3)
    y, x = np.mgrid[:2, :40001].astype(np.float32)
    np.testing.assert_array_equal(remap(image, x, y, cv2.BORDER_CONSTANT), image)
    np.testing.assert_array_equal(perspective_sample(image, np.eye(3), (40001, 2)), image)


def test_cli_defaults_and_explicit_options(monkeypatch, tmp_path):
    import czur_doc.cli as cli
    captured = {}
    class FakePipeline:
        def process(self, *args, **kwargs):
            captured.update(kwargs)
            return {'errors': []}
    def load(*args, **kwargs):
        captured.update(kwargs)
        return FakePipeline()
    monkeypatch.setattr(DocumentPipeline, 'from_pretrained', load)
    for extra, expected in [([], (None, 'white', 'cuda', False)),
                            (['--max-side', '50000', '--fill', 'black', '--device', 'cpu',
                              '--use-finger-mask'], (50000, 'black', 'cpu', True))]:
        monkeypatch.setattr('sys.argv', ['czur-doc', '--input', 'image.jpg',
                                         '--output', str(tmp_path/'out'), *extra])
        with pytest.raises(SystemExit) as e:
            cli.main()
        assert e.value.code == 0
        assert (captured['max_side'], captured['fill'], captured['device'],
                captured['use_finger_mask']) == expected
        assert captured['modes'] == ['auto']
        assert captured['visualize'] is True
        assert captured['return_images'] is False
