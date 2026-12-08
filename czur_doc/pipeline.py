"""Local/Hub model loading and an in-process, reusable document pipeline."""
import json
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace
from huggingface_hub import ModelHubMixin, snapshot_download


class DocumentPipeline(ModelHubMixin, library_name='czur-doc', tags=['image-to-image', 'document-restoration']):
    """YOLO -> four-head Stage1 -> optional, mode-conditioned Stage2.

    Use ``from_pretrained(local_folder_or_hub_id)`` to load a fixed model bundle.
    Instances reuse model weights between process() calls. Calls on one instance
    are serialized, since the detector caches its sampling anchors.
    """
    def __init__(self, model_dir, *, device='cuda', threads=4):
        from .weights import read_config
        if threads < 1:
            raise ValueError('threads must be positive')
        self.model_dir = Path(model_dir).resolve()
        self.config_path = self.model_dir/'config.json'
        self.config = read_config(self.config_path)
        self.device = str(device)
        self.threads = threads
        self._models = None
        self._settings = None
        self._lock = threading.Lock()

    @classmethod
    def _from_pretrained(cls, *, model_id, revision=None, cache_dir=None, force_download=False,
                         local_files_only=False, token=None, config=None, **kwargs):
        if Path(model_id).is_dir():
            folder = Path(model_id)
        else:
            folder = Path(snapshot_download(model_id, revision=revision, cache_dir=cache_dir,
                force_download=force_download, local_files_only=local_files_only, token=token,
                allow_patterns=['config.json', 'weights/*.safetensors', 'README.md',
                                'LICENSE', 'LICENSES/*']))
        return cls(folder, **kwargs)

    def _save_pretrained(self, save_directory):
        """Save the portable model configuration and Safetensors files."""
        target = Path(save_directory).resolve()
        if target == self.model_dir:
            # ModelHubMixin removes config.json before invoking this hook.
            # The verified, unmodified manifest is also kept in memory.
            cfg = json.loads(json.dumps(self._portable_config()))
        else:
            cfg = self._portable_config()
        for name, entry in cfg['weights'].items():
            destination = target/entry['path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = Path(self.config['weights'][name]['path'])
            if source.resolve() != destination.resolve():
                shutil.copyfile(source, destination)
        for name in ('LICENSE', 'README.md'):
            source = self.model_dir/name
            if not source.is_file() and name == 'LICENSE':
                source = Path(__file__).with_name(name)
            if source.is_file() and source.resolve() != (target/name).resolve():
                shutil.copyfile(source, target/name)
        licenses = self.model_dir/'LICENSES'
        if not licenses.is_dir():
            licenses = Path(__file__).with_name('LICENSES')
        if licenses.is_dir() and licenses.resolve() != (target/'LICENSES').resolve():
            shutil.copytree(licenses, target/'LICENSES', dirs_exist_ok=True)
        (target/'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2)+'\n')

    def _portable_config(self):
        cfg = json.loads(json.dumps(self.config))
        for name, entry in cfg['weights'].items():
            entry['path'] = 'weights/'+Path(entry['path']).name
        return cfg

    def process(self, source, output=None, modes=('auto',), *, max_side=None, crop=True,
                dewarp=True, mask=None, use_finger_mask=False, on_no_document='keep',
                fill='white', visualize=False, return_images=True):
        """Return final RGB PIL images, optionally exporting files.

        For a single input, ``report['final']`` is the first selected rendering
        (the dewarped image for ``none``), and ``report['images']`` maps mode
        names to images. Each successful item in ``report['results']`` also
        carries ``final``, ``images`` and JSON-compatible ``metadata``.

        No files are written unless output is supplied. With output, final
        images and JSON metadata are saved; visualize=True additionally saves
        intermediate arrays, overlays and HTML previews. Output must be new.
        Set return_images=False for large export batches to avoid retaining
        images in memory. External masks use final dewarped pixel coordinates.
        """
        from .cli import validate_options
        from .runner import Models, run
        import torch
        import cv2
        modes = [modes] if isinstance(modes, str) else list(modes)
        validate_options(modes, max_side, self.threads, on_no_document, fill)
        if visualize and output is None:
            raise ValueError('visualize=True requires an output directory')
        args = SimpleNamespace(input=Path(source),
            output=Path(output) if output is not None else None, config=self.config_path,
            device=self.device, threads=self.threads, max_side=max_side, modes=modes,
            skip_crop=not crop, skip_dewarp=not dewarp, mask=Path(mask) if mask is not None else None,
            use_finger_mask=use_finger_mask, on_no_document=on_no_document, fill=fill,
            visualize=visualize)
        with self._lock:
            torch.set_num_threads(self.threads)
            cv2.setNumThreads(1)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            settings = (bool(crop), bool(dewarp))
            if self._models is None or self._settings != settings:
                self._models = Models(self.config, self.device, crop=crop, dewarp=dewarp)
                self._settings = settings
            return run(args, models=self._models, cfg=self.config,
                       return_images=return_images, log_progress=False)
