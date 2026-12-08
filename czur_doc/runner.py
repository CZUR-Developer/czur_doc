"""Document inference and output generation."""
import contextlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from .routing import MODES
from .geometry import limited_hw, draw_grid, draw_detection, rectify_heads, repair_mask
from .routing import select_modes
from .visualization import save_gallery

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


from .weights import read_config, load_component
from . import crop_geometry


def read_bgr(path):
    # EXIF orientation applied exactly once for detection and every later stage.
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))[..., ::-1].copy()


def rgb_tensor(bgr, device):
    return torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1)[None].to(device).float()/255


def rgb_tensor_float(rgb,device):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1)))[None].to(device).float()


def bgr_array(rgb):
    if not torch.isfinite(rgb).all():
        raise ValueError('Non-finite filter output')
    return np.rint(rgb[0].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()[..., ::-1]*255).astype(np.uint8)


def write_image(path, array):
    """Save BGR images; JPEG uses quality 95 and full color resolution (4:4:4)."""
    if Path(path).suffix.lower() in ('.jpg', '.jpeg'):
        rgb = array[..., ::-1] if array.ndim == 3 else array
        Image.fromarray(rgb).save(path, format='JPEG', quality=95, subsampling=0)
    elif not cv2.imwrite(str(path), array):
        raise OSError(f'Cannot write {path}')


def detect_quad(model, image, device):
    """Return (confidence, quad); an empty box result uses the full image.

    None confidence marks the fallback, never a model detection score.
    Results with boxes but no reliable quad still return None for policy handling.
    """
    result = model.predict(source=image, imgsz=960, rect=True, conf=.25, iou=.7,
                           max_det=300, device=str(device), verbose=False)[0]
    h, w = image.shape[:2]
    if result.boxes is None or len(result.boxes) == 0:
        return None, full_image_quad(image)
    candidates = []
    if result.keypoints is not None and result.boxes is not None:
        for points, score in zip(result.keypoints.data.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            q = points[:4, :2].astype(np.float32)
            if q.shape != (4, 2) or not np.isfinite(q).all() or score < .5:
                continue
            if not cv2.isContourConvex(q) or cv2.contourArea(q) < w*h*.02:
                continue
            if q[:, 0].min() < -.25*w or q[:, 0].max() > 1.25*w or q[:, 1].min() < -.25*h or q[:, 1].max() > 1.25*h:
                continue
            candidates.append((float(score), q))
    return max(candidates, key=lambda pair: pair[0]) if candidates else None


def full_image_quad(image):
    h, w = image.shape[:2]
    return np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], np.float32)


class Models:
    def __init__(self, cfg, device, crop=True, dewarp=True):
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Supported devices: cpu, cuda:N')
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('CUDA unavailable')
            torch.cuda.set_device(self.device if self.device.index is not None else torch.cuda.current_device())
        self.crop_geometry = crop_geometry
        self.detector = load_component(cfg, 'crop', self.device) if crop else None
        self.cfg = cfg
        self.dewarp = dewarp
        from .models.stage2 import compose
        from .models.native import sharpen
        self.compose, self.sharpen = compose, sharpen
        self.stage1 = load_component(cfg, 'stage1', self.device)
        self.r1 = None

    def load_stage2(self):
        if self.r1 is None:
            self.r1 = load_component(self.cfg, 'r1', self.device)
            if self.r1.config.get('residual_base') != 'embedding':
                raise ValueError('Expected learned source/illumination base')

    @torch.inference_mode()
    def process(self, path, destination, args, *, return_images=False):
        export = destination is not None
        visualize = export and getattr(args, 'visualize', True)
        images = {}
        timings = {}
        begin = time.perf_counter()
        source = read_bgr(path)
        crop = source
        matrix = np.eye(3)
        quad = None
        confidence = None
        crop_status = 'skipped'
        if self.detector is not None:
            found = detect_quad(self.detector, source, self.device)
            if found is None:
                if args.on_no_document == 'error':
                    raise ValueError('No reliable document corners; use --skip-crop or --on-no-document keep explicitly')
                found = None, full_image_quad(source)
            confidence, quad = found
            if confidence is None:
                # Keep every original pixel: perspective sizing rounds to multiples
                # of four and would shrink/resize a pixel-corner full-image quad.
                crop_status = 'no_detection_full_image'
            else:
                quad = self.crop_geometry.order_quad(quad)
                w, h = self.crop_geometry.crop_size(quad, upscale=False)
                target = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
                matrix, _ = cv2.findHomography(quad, target, 0)
                if matrix is None:
                    raise ValueError('Cannot solve crop homography')
                crop = self.crop_geometry.perspective_sample(source, matrix, (w, h))
                crop_status = 'detected'
        timings['crop_seconds'] = time.perf_counter()-begin
        if visualize:
            write_image(destination/'crop.jpg', crop)
            write_image(destination/'detection.jpg', draw_detection(source, quad))
        size = limited_hw(crop.shape[:2], args.max_side)
        tick = time.perf_counter()
        small = cv2.resize(crop, (512,512), interpolation=cv2.INTER_AREA)
        if visualize:
            write_image(destination/'stage1_input.jpg', small)
        # One shared backbone invocation produces all four Stage1 outputs.
        pred = self.stage1(rgb_tensor(small, self.device))
        uv = pred['uv'][0].float().cpu().numpy()
        shadow = pred['shadow'][0].float().permute(1,2,0).cpu().numpy()
        finger = pred['finger'][0,0].float().cpu().numpy()
        probabilities = pred['cls_scores'][0].float().cpu().numpy()
        if not all(np.isfinite(v).all() for v in (uv,shadow,finger,probabilities)):
            raise ValueError('Nonfinite Stage1 prediction')
        modes, classification = select_modes(args.modes, probabilities)
        classification['labels'] = self.cfg['classification']['labels']
        if visualize:
            (destination/'classification.json').write_text(json.dumps(classification,ensure_ascii=False,indent=2)+'\n')
            np.save(destination/'uv.npy',uv,allow_pickle=False)
            np.savez_compressed(destination/'stage1_predictions.npz',uv=uv,shadow=shadow,finger=finger,probabilities=probabilities)
        def save_float(name,value):
            if not visualize:
                return
            a=np.rint(np.clip(value,0,1)*255).astype(np.uint8)
            write_image(destination/name,a[...,::-1] if a.ndim==3 else a)
        save_float('shadow_source512.png',shadow)
        save_float('finger_source512.png',finger)
        timings['stage1_seconds'] = time.perf_counter()-tick
        tick = time.perf_counter()
        fill=getattr(args,'fill','white')
        stages = rectify_heads(source[...,::-1].astype(np.float32)/255,uv,shadow,finger,
                               crop.shape[:2],size,np.linalg.inv(matrix),
                               blur=self.cfg.get('blur_uv',True),dewarp=self.dewarp,fill=fill)
        if visualize:
            write_image(destination/'source_grid.jpg',draw_grid(source,stages['xy'],quad))
        save_float('dewarp_raw.jpg',stages['raw'])
        save_float('dewarp.jpg',stages['filled'])
        save_float('shadow512.png',stages['shadow_warped'])
        save_float('shadow_full.png',stages['shadow_full'])
        save_float('finger_warped512.png',stages['finger_warped'])
        save_float('finger_full.png',stages['finger_full'])
        save_float('deshadow.jpg',stages['deshadow'])
        outside=stages['outside']
        if visualize:
            write_image(destination/'out_of_source.png',outside.astype(np.uint8)*255)
        external=None
        if args.mask:
            with Image.open(args.mask) as im:
                external=np.asarray(ImageOps.exif_transpose(im).convert('L')).astype(np.float32)/255
            if external.shape != size:
                raise ValueError(f'Mask must align to dewarp.jpg: expected {size}, got {external.shape}')
        use_finger=getattr(args,'use_finger_mask',False)
        mask=repair_mask(stages['finger_full'],use_finger_mask=use_finger,external=external)
        save_float('mask.png',mask)
        timings['remap_and_inputs_seconds'] = time.perf_counter()-tick
        filters={}
        final = None
        if modes:
            tick=time.perf_counter();self.load_stage2()
            timings['stage2_load_seconds']=time.perf_counter()-tick
            src=rgb_tensor_float(stages['filled'],self.device)
            D=rgb_tensor_float(stages['deshadow'],self.device)
            mask_t=torch.from_numpy(mask.copy())[None,None].to(self.device)
            h,w=size;ph,pw=(-h)%32,(-w)%32
            inputs=torch.cat((F.pad(D,(0,pw,0,ph),mode='replicate'),
                              F.pad(mask_t,(0,pw,0,ph)),
                              F.pad(src,(0,pw,0,ph),mode='replicate')),1)
            for mode in modes:
                tick=time.perf_counter()
                ids=torch.tensor([MODES.index(mode)],device=self.device,dtype=torch.long)
                amp=(torch.autocast('cuda',dtype=torch.bfloat16) if self.device.type=='cuda' else contextlib.nullcontext())
                with amp:result=self.r1(inputs,ids)
                prediction=self.compose(src,result['residual'][:,:,:h,:w],deshadow=D,
                                        residual_base='embedding',base_alpha=result['base_alpha'])
                if mode in ('enhance','certificate','background'):prediction=self.sharpen(prediction)
                rendered = bgr_array(prediction)
                if export:
                    write_image(destination/f'{mode}.jpg', rendered)
                if return_images:
                    images[mode] = Image.fromarray(rendered[..., ::-1].copy())
                if mode == modes[0]:
                    if export:
                        write_image(destination/'final.jpg', rendered)
                    if return_images:
                        final = images[mode]
                filters[mode]=dict(file=f'{mode}.jpg' if export else None,
                                   seconds=time.perf_counter()-tick,
                                   base_alpha=float(result['base_alpha'].item()))
                del result,prediction
        else:
            rendered = np.rint(np.clip(stages['filled'], 0, 1)*255).astype(np.uint8)
            if export:
                write_image(destination/'dewarp.jpg', rendered[..., ::-1])
                write_image(destination/'final.jpg', rendered[..., ::-1])
            if return_images:
                final = Image.fromarray(rendered)
                images['none'] = final
        result=dict(input=path.name,source_hw=list(source.shape[:2]),crop_hw=list(crop.shape[:2]),
                    output_hw=list(size),crop_status=crop_status,crop_confidence=confidence,
                    corners_xy=quad.tolist() if quad is not None else None,
                    crop_box_xyxy=([*quad.min(axis=0).tolist(), *quad.max(axis=0).tolist()]
                                   if quad is not None else None),
                    original_to_crop_homography=matrix.tolist(),
                    uv=dict(xy_min=uv.min((0,1)).tolist(),xy_max=uv.max((0,1)).tolist(),
                            convention='normalized output-to-crop xy; align_corners=False; no clamp',
                            blur_displacement=self.cfg.get('blur_uv',True),applied=self.dewarp),
                    sampling='Stage1 UV displacement upsample -> crop pixels -> inverse H -> full original pixels',
                    border=fill,
                    out_of_source_pixels=int(outside.sum()),mask_nonzero_pixels=int((mask>0).sum()),
                    use_finger_mask=use_finger,mask_source=dict(finger='stage1' if use_finger else 'disabled',
                    out_of_source='fill only; excluded from repair mask',external=bool(args.mask)),
                    classification=classification,filters=filters,stage2_skipped=not modes,
                    final_file='final.jpg' if export else None,
                    timings=timings)
        if visualize:
            save_gallery(destination,result)
        result['total_seconds']=time.perf_counter()-begin
        if return_images:
            result.update(final=final, images=images)
        return result


def run(args, models=None, cfg=None, *, return_images=True, log_progress=True):
    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output is not None else None
    config_path = args.config.expanduser().absolute()
    if not source.exists():
        raise FileNotFoundError(source)
    if output is not None:
        if output.exists():
            raise FileExistsError(f'Output exists; choose a new directory: {output}')
        if source.is_dir() and output.is_relative_to(source):
            raise ValueError('Output must be outside the input directory')
    if getattr(args, 'visualize', False) and output is None:
        raise ValueError('visualize=True requires an output directory')
    paths = [source] if source.is_file() else sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError('No input images')
    if args.mask and not source.is_file():
        raise ValueError('--mask is only supported for a single input image')
    if args.mask:
        args.mask = args.mask.expanduser().resolve()
        if not args.mask.is_file():
            raise FileNotFoundError(args.mask)
    cfg = cfg or read_config(config_path)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = models or Models(cfg, args.device, not args.skip_crop, not args.skip_dewarp)
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    # Keep the on-disk report JSON-only, separate from returned PIL images.
    summary = {'schema': 2, 'device': str(models.device),
               'precision': 'CUDA R1 BF16, other models FP32' if models.device.type == 'cuda' else 'FP32',
               'modes': args.modes, 'results': [], 'errors': []}
    results = []

    def save_report():
        if output is not None:
            tmp = output/'summary.tmp'
            tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
            tmp.replace(output/'summary.json')

    save_report()
    for index, path in enumerate(paths, 1):
        relative = Path(path.name) if source.is_file() else path.relative_to(source)
        dest = None
        temporary = None
        if output is not None:
            dest = output/relative.parent/(relative.name+'.result')
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix='.pending-', dir=dest.parent))
        try:
            metadata = models.process(path, temporary, args, return_images=return_images)
            final = metadata.pop('final', None)
            images = metadata.pop('images', {})
            if temporary is not None:
                (temporary/'result.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
                temporary.rename(dest)
            entry = {'input': str(relative),
                     'directory': str(dest.relative_to(output)) if dest is not None else None,
                     'seconds': metadata['total_seconds']}
            summary['results'].append(entry)
            results.append(dict(entry, metadata=metadata, final=final, images=images))
            if log_progress:
                print(f'[{index}/{len(paths)}] {path.name} → {dest or "memory"} ({metadata["total_seconds"]:.2f}s)', flush=True)
        except Exception as error:
            summary['errors'].append({'input': str(path), 'error': str(error)})
            if log_progress:
                print(f'ERROR {path}: {error}', file=sys.stderr, flush=True)
        finally:
            if temporary is not None and temporary.exists():
                shutil.rmtree(temporary)
            save_report()
    single = results[0] if source.is_file() and results else None
    return dict(summary, results=results,
                final=single['final'] if single is not None else None,
                images=single['images'] if single is not None else {})
