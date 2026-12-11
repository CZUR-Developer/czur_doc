"""PaddleOCR-VL single-image or resumable Real5 directory inference."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

# Must be configured before importing Paddle.
os.environ.setdefault('CUDA_MODULE_LOADING', 'EAGER')

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = ROOT / 'Real5-OmniDocBench/Real5-OmniDocBench-Illumination/book_en_[搬书匠#20][HTML5 Canvas].2011.英文版_page_208.png'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def save_rectified_page(image_path, result_path, output_path):
    """Export the native layout correction on a fitted, white full-page canvas."""
    import cv2
    import numpy as np
    from paddlex.inference.pipelines.components.common.page_rectify import plan_page_correction

    data = json.loads(result_path.read_text(encoding='utf-8'))
    if data['model_settings'].get('use_doc_preprocessor'):
        raise RuntimeError('Full-page export expects document preprocessing disabled')
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f'Cannot read {image_path}')
    params = data['layout_det_res'].get('warp_params')
    correction = plan_page_correction(image.shape, params) if params is not None else None
    matrix = None
    mode = 'unchanged'
    if correction is not None and correction.homography is not None:
        mode = 'homography'
        h, w = image.shape[:2]
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        warped = cv2.perspectiveTransform(corners[None], correction.homography)[0]
        lower = np.floor(warped.min(axis=0))
        upper = np.ceil(warped.max(axis=0))
        width, height = (upper - lower).astype(int)
        matrix = np.array([[1., 0., -lower[0]], [0., 1., -lower[1]], [0., 0., 1.]]) @ correction.homography
        image = cv2.warpPerspective(image, matrix, (int(width), int(height)), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    elif correction is not None and correction.rot90_k:
        mode = 'quarter_turn'
        image = np.ascontiguousarray(np.rot90(image, correction.rot90_k))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError(f'Cannot save {output_path}')
    metadata = dict(source=str(image_path), output=str(output_path), mode=mode,
                    warp_params=params, output_shape=list(image.shape),
                    homography=matrix.tolist() if matrix is not None else None,
                    rot90_k=correction.rot90_k if correction is not None else 0,
                    conf_thresh=0.9, min_roll=2.0, min_shear=2.0, min_keystone=2.0)
    output_path.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_IMAGE)
    parser.add_argument('--save-dir', type=Path, default=Path('output'))
    parser.add_argument('--device', default='gpu:0')
    parser.add_argument('--server-url', default='http://localhost:8000/v1')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--all-images', action='store_true', help='递归处理全部图片，不限制 Real5 子目录')
    parser.add_argument('--limit', type=int, default=0, help='分片后最多处理图片数，0 表示全部')
    parser.add_argument('--save-rectified-pages', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error('shard-index must be in [0, num-shards)')
    if args.limit < 0:
        parser.error('limit must be >= 0')
    source = args.source.resolve()
    if source.is_file():
        images = [source]
    else:
        groups = [] if args.all_images else sorted(p for p in source.glob('Real5*') if p.is_dir())
        images = sorted(p for group in (groups or [source]) for p in group.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    images = images[args.shard_index::args.num_shards]
    if args.limit:
        images = images[:args.limit]
    if not images:
        raise ValueError(f'No images in {source}')
    # 输出以 stem 命名，提前阻止 page.jpg / page.png 相互覆盖。
    output_names = set()
    for image in images:
        key = (image.parent, image.stem)
        if key in output_names:
            raise ValueError(f'同目录存在同名不同扩展名图片，会覆盖结果：{image}')
        output_names.add(key)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.save_dir / f'progress_{args.shard_index}.jsonl'
    from paddleocr import PaddleOCRVL
    pipeline = PaddleOCRVL(pipeline_version="v1.8", device=args.device, use_layout_deform=True, vl_rec_backend="vllm-server", vl_rec_server_url=args.server_url)

    failures = 0
    for index, image in enumerate(images, 1):
        relative = Path('.') if source.is_file() else image.parent.relative_to(source)
        dest = args.save_dir / relative
        rectified = args.save_dir.parent / 'rectified_pages' / relative / (image.stem + '.png')
        done = dest / '.completed' / (image.stem + '.json')
        if args.resume and (not args.save_rectified_pages or (rectified.exists() and rectified.with_suffix('.json').exists())) and done.exists() and (dest / (image.stem + '.md')).exists() and (dest / (image.stem + '_res.json')).exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        event = {'image': str(image), 'index': index, 'total': len(images), 'started': time.time()}
        print(f'START [{index}/{len(images)}] {image}', flush=True)
        try:
            count = 0
            for result in pipeline.predict(str(image)):
                result.save_to_json(save_path=str(dest))
                result.save_to_markdown(save_path=str(dest))
                count += 1
            if count != 1 or not (dest / (image.stem + '.md')).exists() or not (dest / (image.stem + '_res.json')).exists():
                raise RuntimeError(f'Expected one page result; got {count}')
            if args.save_rectified_pages:
                event['rectification_mode'] = save_rectified_page(image, dest / (image.stem + '_res.json'), rectified)
            event.update(status='ok', seconds=time.monotonic()-start)
            done.parent.mkdir(exist_ok=True)
            temp = done.with_suffix('.tmp')
            temp.write_text(json.dumps(event, ensure_ascii=False), encoding='utf-8')
            temp.replace(done)
        except Exception:
            failures += 1
            event.update(status='error', seconds=time.monotonic()-start, error=traceback.format_exc())
            traceback.print_exc()
        with log_path.open('a', encoding='utf-8') as log:
            log.write(json.dumps(event, ensure_ascii=False) + '\n')
        print(f'{event["status"].upper()} [{index}/{len(images)}] {event["seconds"]:.1f}s {image.name}', flush=True)
    if failures:
        raise SystemExit(f'{failures} images failed; rerun with --resume to retry')


if __name__ == '__main__':
    main()
