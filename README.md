
<h2 align="center">CzurDoc: A Two-Stage Multitask Pipeline for Document<br>Rectification and Mode-Conditioned Enhancement</h2>

<p align="center">Document preprocessing for downstream OCR, reading and retention.</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.14922">
    <img src="https://img.shields.io/badge/arXiv-2612.14922-B31B1B" alt="arXiv:2612.14922">
  </a>
  <a href="https://github.com/CZUR-Developer/czur_doc/">
    <img src="https://img.shields.io/badge/GitHub-CZUR--Developer-181717?logo=github&amp;logoColor=white" alt="GitHub">
  </a>
  <a href="https://huggingface.co/CZUR-Research/czur_doc_small">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-black?labelColor=FFD21E" alt="Hugging Face">
  </a>
  <a href="https://modelscope.cn/models/CZUR/czur_doc_small">
    <img src="https://img.shields.io/badge/ModelScope-CZUR-624AFF" alt="ModelScope">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/CZUR%20License-Apache%202.0-73A839" alt="CZUR license: Apache 2.0">
  </a>
</p>

<p align="center">📝 <a href="https://arxiv.org/abs/2612.14922"><strong>Technical Report · arXiv:2612.14922</strong></a></p>

<p align="center"><a href="https://c.czur.com/m/a/3SaFJbLeWk">Support on CZUR Image+ Software: Soon</a></p>

<p align="center">
  <a href="README.md">English</a> · <a href="README_zh.md">简体中文</a>
</p>

CzurDoc is a two-stage multitask pipeline. **DocPriorNet** jointly estimates page geometry, illumination, finger masks and appearance classes from a 512 × 512 input. **CMUNet** combines shared processing with mode conditioning and coarse-scale sparse experts to support different rendering goals. An optional four-corner YOLO detector precedes these two stages.

- **Rectify from the original image.** The learned UV field guides original-image sampling, including valid pixels beyond the detected crop.
- **Choose the rendering intent.** Use automatic selection or request general enhancement, certificate/receipt rendering, background removal, photo restoration or original-color rendering.
- **Inspect each step.** Export detection overlays, projected UV grids, illumination, masks and an HTML preview. Finger repair is optional.

This repository provides the **Small** inference model. The accompanying [technical report](https://arxiv.org/abs/2612.14922) is available on arXiv. CPU and CUDA are supported.

[OCR results](#ocr-improvement) · [Pipeline examples](#from-capture-to-restored-page) · [Appearance comparison](#appearance-enhancement) · [Quick start](#quick-start)

## OCR improvement

On Wild-OmniDocBench, CzurDoc cropping and dewarping improve the overall scores of the tested OCR systems under the reported protocols. **Appearance enhancement is disabled in this comparison.** CzurDoc preprocesses images for an external OCR system; it does not recognize text itself.

[![Overall OCR scores before and after CzurDoc cropping and dewarping](docs/assets/ocr_overview.png)](docs/assets/ocr_overview.png)

*The top and bottom panels use OmniDocBench v1.6 and v1.5 evaluation protocols, respectively. Read each protocol separately; detailed scores and evaluation settings are provided in the [technical report](https://arxiv.org/abs/2612.14922).*

## From capture to restored page

[![Original captures, projected UV grids, dewarped pages and automatic restoration](docs/assets/pipeline_examples.jpg)](docs/assets/pipeline_examples.jpg)

*Each column follows one input. From top to bottom: original capture, inverse-UV sampling grid projected onto the original image, dewarped page, and final output with automatic appearance selection. The last two rows separate geometric correction from appearance restoration.*

DocPriorNet shares one backbone across four tasks: inverse UV prediction, illumination estimation, finger segmentation and seven-class appearance classification. Its UV field aligns RGB, illumination and masks before CMUNet restores the page. DocPriorNet and CMUNet contain **33.47M** and **20.17M** parameters, respectively (53.64M combined, excluding the crop detector).

[Architecture and inference details](docs/INFERENCE.md)

## Appearance enhancement

Click any comparison figure to view it at full resolution.

[![Qualitative appearance comparison on selected RealDAE test images](docs/assets/appearance_comparison.jpg)](docs/assets/appearance_comparison.jpg)

*Selected RealDAE test images compare CzurDoc with DocProj, UDoc-GAN, GCDRNet, DocRes and the supplied references. RealDAE was not used for training; these examples illustrate appearance behavior on an unseen dataset. This compares enhancement methods; the pipeline figure above shows the automatically selected mode.*

## Quick start

Use Python 3.10+ and install a PyTorch/torchvision build suitable for your CPU or CUDA environment, then install the inference package:

```bash
git clone https://github.com/CZUR-Developer/czur_doc.git
cd czur_doc
python -m pip install .
```

Run the full pipeline. The configuration and weights are downloaded from Hugging Face:

```bash
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/document
```

The defaults are **CUDA**, **automatic filter selection**, **white out-of-image fill** and **finger repair disabled**. There is no fixed longest-edge limit; available memory determines the practical image size. CLI calls require a **new output directory**; Python exports are optional.

```bash
# Export several rendering modes for the same input
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/filters \
  --mode enhance certificate background photo

# Enable finger repair
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/repair --use-finger-mask

# Crop and dewarp without Stage2 restoration
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/dewarp --mode none
```

Use `--device cpu` for CPU inference (four threads by default), or `--device cuda:0` to choose a GPU. `python -m czur_doc` is equivalent to `czur-doc`. Inputs may be a single image or a directory.

### Python API

```python
from czur_doc import DocumentPipeline

pipeline = DocumentPipeline.from_pretrained(
    "CZUR-Research/czur_doc_small", device="cuda"
)
result = pipeline.process("data/document.jpg", modes=("auto",))
if result["errors"]:
    raise RuntimeError(result["errors"])
result["final"].save("restored.jpg", quality=95, subsampling=0)  # RGB PIL.Image.Image
```

The default device is **GPU (`cuda`)**; select `device="cpu"` explicitly for CPU inference. `process()` returns images in memory and writes no files by default. For a single image, `result["final"]` is the first resolved mode; `result["images"]` contains all requested modes. With `modes=("none",)`, the final image is the dewarped page and the mode key is `"none"`.

To export intermediate results and an HTML preview, supply a new output directory and enable visualization:

```python
result = pipeline.process(
    "data/document.jpg",
    output="results/python_document",
    visualize=True,
)
```

Exported page images use **JPEG quality 95 with 4:4:4 color sampling**. Masks remain lossless PNG; returned PIL images retain the uncompressed pixels. Supplying `output` without `visualize=True` saves final images and JSON metadata only. Directory inputs return each successful image in `result["results"]`; see the [return-value reference](docs/INFERENCE.md#python-return-values). For large export batches, use `return_images=False` to avoid keeping all images in memory.

`from_pretrained()` also accepts a local model directory and supports `revision`, `cache_dir`, `token` and `local_files_only`. Model code comes from this package; `trust_remote_code` is not required. `save_pretrained()` exports configuration and weights. The wheel contains code; weights are loaded separately from a model directory or the Hub.

For a local checkout containing `config.json` and `weights/`, use `--model . --local-files-only`, or `DocumentPipeline.from_pretrained("./", device="cuda", local_files_only=True)`.

## Rendering controls

### Rendering modes

| Mode | Behavior |
|---|---|
| `auto` | Select a rendering mode from the predicted appearance category |
| `enhance` | General document enhancement |
| `certificate` | Identity documents, certificates and receipts |
| `background` | Remove paper tint for a clean reading background |
| `photo` | Photo-oriented restoration |
| `original` | Original-color rendering with optional mask-guided repair |
| `none` | Crop and dewarp, bypassing Stage2 |

Automatic selection maps class 0 to `background`, classes 1–2 to `certificate`, and classes 3–6 to `enhance`. Select `photo` or `original` explicitly when needed.

### Enhancement only

For an already cropped and flat page, skip both geometric steps and compare the five rendering modes:

```bash
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/appearance_only \
  --skip-crop --skip-dewarp \
  --mode enhance certificate background photo original
```

DocPriorNet still predicts illumination, finger probabilities and appearance categories. This command saves one image per requested mode; `final.jpg` is the first requested mode (`enhance` here). Open `results/appearance_only/document.jpg.result/index.html` to inspect them together.

### Size, fill and repair controls

- **Resolution:** preserve the crop's aspect ratio and pixel dimensions by default. `--max-side 4096` optionally caps the longest edge without enlarging smaller images; omit it or use `0` for no limit. The Python equivalent is `max_side=None`.
- **Sampling fill:** `--fill white` (default, RGB 255), `shadow`, `replicate` or `black`. Fill applies only outside the complete source image; valid pixels outside the detection quadrilateral remain accessible.
- **Repair:** `--use-finger-mask` enables the predicted finger mask. An external `--mask` must match the final `dewarp.jpg` dimensions and coordinate frame. Mask-guided repair produces a plausible reconstruction of occluded regions. OOB pixels use the selected fill policy and are not automatically added to the repair mask; without finger repair or an external mask, the mask is all zeros.
- **Partial pipelines:** `--skip-crop` accepts an already cropped input; `--skip-dewarp` skips UV remapping while retaining illumination, finger and appearance predictions.

Stage2 processes the rectified image and merged repair regions. Use `--mode none` to inspect geometric correction and its fill policy alone. See the [inference guide](docs/INFERENCE.md) for mask alignment and output files.

## Files and outputs

| Path | Contents |
|---|---|
| `config.json` | Inference architecture, class mapping and weight checksums |
| `weights/` | Crop detector, DocPriorNet and CMUNet Safetensors weights |
| `czur_doc/` | Python package and command-line interface |
| `data/` | Example inputs |
| `docs/` | Figures and inference guide |

CLI runs and Python calls with `visualize=True` save the final image, requested filter outputs, detection overlays, source-projected UV grids, illumination and masks, class probabilities, JSON results and per-image HTML previews. The [inference guide](docs/INFERENCE.md#saved-results) lists the main filenames.

## OCR Bench
see [bench](./bench/README.md)

## Report and future versions

**Technical report: [arXiv:2612.14922](https://arxiv.org/abs/2612.14922).** We welcome suggestions and failure cases through the project repositories. Future work will broaden evaluation and application coverage, and may include a smaller `czur_doc_tiny` model aimed at edge deployment.

## Citation

If CzurDoc is useful in your research or applications, please cite the technical report:

```bibtex
@misc{huang2026czurdoc,
  title={CzurDoc: A Two-Stage Multitask Pipeline for Document Rectification and Mode-Conditioned Enhancement},
  author={Tianyu Huang and Haowei Li and Kaikai Pang and Nannan Teng and Zhiwei Wang and Chunyu Xi and Kang Zhou and Baozhu Zou},
  year={2026},
  eprint={2612.14922},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.14922}
}
```

## License

CZUR-authored code and model weights use [Apache License 2.0](LICENSE). The YOLO detection component includes third-party code under AGPL-3.0 and retains its license terms; see [third-party licenses](LICENSES/README.md).
