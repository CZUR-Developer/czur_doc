"""CLI validation stays independent of model imports and GPU allocation."""
import argparse
import sys
from pathlib import Path
from .routing import MODES
DEFAULT_CONFIG = Path(__file__).resolve().parents[1]/"config.json"
from .routing import SELECTORS
from .geometry import FILL_MODES


def validate_options(modes, max_side, threads, on_no_document, fill='white'):
    if not modes or any(m not in SELECTORS for m in modes) or len(set(modes)) != len(modes):
        raise ValueError(f'modes must be unique members of {SELECTORS}')
    if 'none' in modes and len(modes) != 1:
        raise ValueError('none must be used alone to bypass Stage2')
    if max_side is not None and (not isinstance(max_side, int) or isinstance(max_side, bool) or max_side < 0):
        raise ValueError('max-side must be a positive integer, 0 or None for no limit')
    if fill not in FILL_MODES:
        raise ValueError(f'fill must be one of {FILL_MODES}')
    if threads < 1:
        raise ValueError('threads must be positive')
    if on_no_document not in ('error', 'keep'):
        raise ValueError('on-no-document must be error or keep')


def main():
    p = argparse.ArgumentParser(description='CZUR Doc Small preview: YOLO → Stage1 UV/shadow/finger/class → optional Stage2')
    from . import __version__
    p.add_argument('--version', action='version', version=f'czur-doc {__version__}')
    p.add_argument('--input', type=Path, required=True, help='Single image or recursive image directory')
    p.add_argument('--output', type=Path, required=True, help='New output directory; never overwrites results')
    p.add_argument('--model', default=str(DEFAULT_CONFIG.parent), help='Local model folder or Hugging Face repository ID')
    p.add_argument('--revision', help='Hub commit/tag/branch; pin a commit for reproducibility')
    p.add_argument('--local-files-only', action='store_true', help='Use only local files / Hub cache')
    p.add_argument('--device', default='cuda', help='cuda (default), cuda:N or cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--modes', '--mode', '--filter', nargs='+', choices=SELECTORS, default=['auto'],
                   help='auto routes Stage1 class; explicit filters override; none bypasses Stage2')
    p.add_argument('--max-side', type=int, default=None, help='Optional longest edge; omitted or 0 keeps full resolution')
    p.add_argument('--fill', choices=FILL_MODES, default='white', help='Out-of-image fill: white (255), shadow, replicate or black (0)')
    p.add_argument('--skip-crop', action='store_true', help='Input is already cropped')
    p.add_argument('--skip-dewarp', action='store_true', help='Skip UV remapping; keep Stage1 shadow/finger/class predictions')
    p.add_argument('--on-no-document', choices=['error', 'keep'], default='keep',
                   help='Policy for boxes without reliable corners; empty boxes always use full image')
    p.add_argument('--mask', type=Path, help='Single-image only: grayscale mask aligned to saved dewarp.jpg')
    p.add_argument('--use-finger-mask', action='store_true', help='Use Stage1 finger probability mask after UV remap for Stage2 repair')
    a = p.parse_args()
    try:
        validate_options(a.modes, a.max_side, a.threads, a.on_no_document, a.fill)
        from .pipeline import DocumentPipeline
        pipeline = DocumentPipeline.from_pretrained(a.model, device=a.device, threads=a.threads,
            revision=a.revision, local_files_only=a.local_files_only)
        report = pipeline.process(a.input, a.output, modes=a.modes, max_side=a.max_side,
            crop=not a.skip_crop, dewarp=not a.skip_dewarp, mask=a.mask,
            use_finger_mask=a.use_finger_mask, on_no_document=a.on_no_document, fill=a.fill,
            visualize=True, return_images=False)
        for error in report['errors']:
            print(f"ERROR {error['input']}: {error['error']}", file=sys.stderr)
        raise SystemExit(1 if report['errors'] else 0)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        p.error(str(error))
