"""Public API returns usable RGB images without requiring filesystem exports."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from czur_doc import DocumentPipeline

ROOT = Path(__file__).resolve().parents[2]
ALL_MODES = ('original', 'enhance', 'certificate', 'background', 'photo')


@pytest.fixture(scope='module')
def pipeline():
    return DocumentPipeline.from_pretrained(ROOT, device='cpu', local_files_only=True)


@pytest.fixture
def source(tmp_path):
    # Distinct RGB channels catch accidental BGR images in the public return value.
    pixels = np.zeros((65, 97, 3), np.uint8)
    pixels[..., 0] = np.arange(97, dtype=np.uint8)[None] * 2
    pixels[..., 1] = 47
    pixels[..., 2] = 211
    path = tmp_path/'page.png'
    Image.fromarray(pixels).save(path)
    return path


def test_default_api_never_writes_images_arrays_or_tempfiles(pipeline, source):
    import czur_doc.runner as runner
    with patch.object(runner, 'write_image', side_effect=AssertionError('disk image write')), \
         patch.object(runner, 'save_gallery', side_effect=AssertionError('gallery write')), \
         patch.object(runner.np, 'save', side_effect=AssertionError('array write')), \
         patch.object(runner.np, 'savez_compressed', side_effect=AssertionError('array write')), \
         patch.object(runner.tempfile, 'mkdtemp', side_effect=AssertionError('temporary export')):
        report = pipeline.process(source, modes=ALL_MODES, max_side=64, crop=False)
    assert not report['errors']
    assert report['final'] is report['images']['original']
    assert set(report['images']) == set(ALL_MODES)
    assert report['final'].mode == 'RGB'
    assert report['final'].size == (64, 43)
    assert report['results'][0]['directory'] is None
    assert report['results'][0]['metadata']['final_file'] is None


@pytest.mark.parametrize('modes', [('none',), ('auto',), ALL_MODES])
def test_jpeg_exports_preserve_in_memory_results(pipeline, source, tmp_path, modes):
    memory = pipeline.process(source, modes=modes, max_side=64)
    exported = pipeline.process(source, tmp_path/'visual', modes=modes,
                                max_side=64, visualize=True)
    assert not memory['errors'] and not exported['errors']
    folder = tmp_path/'visual/page.png.result'
    np.testing.assert_array_equal(np.asarray(memory['final']), np.asarray(exported['final']))
    with Image.open(folder/'final.jpg') as saved:
        assert saved.format=='JPEG' and saved.mode=='RGB'
        assert saved.size==memory['final'].size
        assert np.abs(np.asarray(memory['final']).astype(float)-np.asarray(saved)).mean()<3
    for mode, image in exported['images'].items():
        filename = 'dewarp.jpg' if mode == 'none' else f'{mode}.jpg'
        np.testing.assert_array_equal(np.asarray(image),np.asarray(memory['images'][mode]))
        with Image.open(folder/filename) as saved:
            assert saved.format=='JPEG' and saved.size==image.size
            assert np.abs(np.asarray(image).astype(float)-np.asarray(saved)).mean()<3
    assert exported['final'] is next(iter(exported['images'].values()))
    assert (folder/'index.html').is_file()
    assert (folder/'stage1_predictions.npz').is_file()
    assert (folder/'source_grid.jpg').is_file()
    assert not (folder/'final.png').exists()
    assert exported['results'][0]['metadata']['final_file']=='final.jpg'
    for mode,details in exported['results'][0]['metadata']['filters'].items():
        assert details['file']==f'{mode}.jpg'
    for name in ('mask.png','finger_full.png','shadow_full.png'):
        with Image.open(folder/name) as saved:
            assert saved.format=='PNG'
    html=(folder/'index.html').read_text()
    assert 'final.jpg' in html and 'final.png' not in html
    summary = json.loads((tmp_path/'visual/summary.json').read_text())
    assert 'final' not in summary and 'images' not in summary


def test_output_without_visualization_saves_only_results(pipeline, source, tmp_path):
    report = pipeline.process(source, tmp_path/'minimal', modes=('photo',), max_side=64)
    assert not report['errors']
    folder = tmp_path/'minimal/page.png.result'
    assert {p.name for p in folder.iterdir()} == {'final.jpg', 'photo.jpg', 'result.json'}
    with Image.open(folder/'final.jpg') as saved:
        assert saved.format=='JPEG' and saved.size==report['final'].size
        assert np.abs(np.asarray(report['final']).astype(float)-np.asarray(saved)).mean()<3
    # The disk report stays JSON-serializable and contains no PIL image objects.
    json.loads((folder/'result.json').read_text())
    with pytest.raises(FileExistsError):
        pipeline.process(source, tmp_path/'minimal', max_side=64)


def test_batch_keeps_per_image_results_and_reports_failures(pipeline, source, tmp_path):
    inputs = tmp_path/'inputs'
    for subdir in ('a', 'b'):
        folder = inputs/subdir
        folder.mkdir(parents=True)
        (folder/'page.png').write_bytes(source.read_bytes())
    (inputs/'broken.png').write_bytes(b'not an image')
    report = pipeline.process(inputs, modes=('none',), max_side=64)
    assert report['final'] is None and report['images'] == {}
    assert len(report['results']) == 2 and len(report['errors']) == 1
    assert {entry['input'] for entry in report['results']} == {'a/page.png', 'b/page.png'}
    for entry in report['results']:
        assert entry['final'].mode == 'RGB'
        assert entry['final'] is entry['images']['none']
        assert entry['metadata']['stage2_skipped']
        assert entry['directory'] is None


def test_visualization_requires_directory_and_export_can_skip_memory_images(pipeline, source, tmp_path):
    with pytest.raises(ValueError, match='requires an output directory'):
        pipeline.process(source, visualize=True)
    report = pipeline.process(source, tmp_path/'export', modes=('none',),
                              max_side=64, return_images=False, visualize=True)
    assert not report['errors']
    assert report['final'] is None and report['images'] == {}
    assert report['results'][0]['final'] is None
    assert (tmp_path/'export/page.png.result/final.jpg').is_file()


def test_rgb_passthrough_without_geometry(pipeline, source):
    report = pipeline.process(source, modes=('none',), crop=False, dewarp=False)
    assert not report['errors']
    with Image.open(source) as original:
        np.testing.assert_array_equal(np.asarray(report['final']), np.asarray(original))
