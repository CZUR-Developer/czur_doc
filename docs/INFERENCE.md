# Architecture and inference

[Home](../README.md) · [Technical report: arXiv:2612.14922](https://arxiv.org/abs/2612.14922)

## Two stages after optional cropping

![CzurDoc architecture: DocPriorNet and mode-conditioned CMUNet](assets/architecture.png)

1. **Optional crop detector:** a YOLO four-corner model defines a perspective crop and its transform from the original image.
2. **DocPriorNet:** a shared ConvNeXt-V2 backbone processes a 512 × 512 copy. Four heads predict a two-channel 128 × 128 inverse UV field, three-channel illumination, one-channel finger probabilities and a seven-class image-level appearance distribution.
3. **Coordinate alignment:** the expanded UV field samples RGB from the original image and aligns illumination and masks to the rectified output.
4. **CMUNet:** a mode-conditioned encoder–decoder restores the aligned page. Low-level processing is shared; mode embeddings modulate all scales. Coarse scales contain one shared expert branch and four routed experts, with two routed experts active per spatial token.

DocPriorNet contains 33.47M parameters and CMUNet 20.17M (53.64M combined, excluding the crop detector). CMUNet runs at the requested output dimensions rather than a fixed square resolution.

## Original-image sampling

The inverse UV map specifies where each rectified output pixel samples the source. Its displacement from the identity grid is smoothed and bilinearly expanded, then composed with the inverse crop homography to reach the original-image frame.

Coordinates are not clipped to the detection quadrilateral. Pixels beyond the crop remain available if they are inside the complete source image. True source overflow is evaluated after grid expansion and inverse projection.

Illumination is remapped with edge replication; finger probabilities use zero fill outside the crop. RGB overflow supports `white` (default), `shadow`, `replicate` and `black`. Shadow fill takes the rectified illumination value, yielding a neutral background after illumination division.

Output dimensions preserve the crop's aspect ratio and original pixel size. The optional `max_side` limit scales down oversized images. Device memory bounds the practical resolution.

## Masks and restoration

Let `I` be rectified RGB, `S` aligned illumination and `P` aligned finger probabilities:

```text
M = clip(use_finger_mask × P + external_mask, 0, 1)
D = I / max(S, 0.001)
```

`use_finger_mask` defaults to false. Source overflow (OOB) uses the selected RGB fill policy and is not automatically added to the repair mask. With no finger repair or external mask, the repair mask is all zeros. An explicit external mask may still request repair in an OOB region. External masks must use the **final rectified coordinate frame** and match `dewarp.jpg` dimensions. Callers transform source- or crop-frame masks before submission. The CLI accepts a grayscale external mask for a single input through `--mask`; it can mark unwanted regions beyond fingers.

CMUNet takes seven channels in the order `[D, M, I]`, padded to multiples of 32. It predicts a mode-conditioned residual and a learned mode-level scalar gate:

```text
prediction = (1 − alpha_mode) × I + alpha_mode × D + residual
```

Padding is removed before export. `enhance`, `certificate` and `background` apply deterministic sharpening; `photo` and `original` skip it. Each selected mode runs one forward pass through the shared restoration network. `none` bypasses Stage2 entirely. Floating weights are stored as FP32; CUDA inference uses BF16 autocast for CMUNet, while the remaining models and CPU inference use FP32.

## Automatic selection

| Class | Appearance category | Automatic mode |
|---|---|---|
| 0 | White document | `background` |
| 1 | Gradient-colored receipt or solid-color paper | `certificate` |
| 2 | Identity document or certificate | `certificate` |
| 3 | Full-color document | `enhance` |
| 4 | Partially colored document | `enhance` |
| 5 | Full-color non-document image | `enhance` |
| 6 | Bright white image | `enhance` |

Manual selection uses the requested mode. Combining `auto` with explicit modes produces the resolved modes with duplicates removed. Select `photo` or `original` explicitly. `original` is a learned original-color rendering/repair mode; `none` exports geometric preprocessing without restoration.

## Runnable examples

Install the package using the [quick start](../README.md#quick-start). These examples use the same CLI on CPU, with a longest edge of 1024 for a small first run. Remove `--max-side 1024` to retain the input crop's full dimensions. Use a fresh output directory for each call.

### Full pipeline

```bash
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/full_cpu \
  --device cpu --max-side 1024 --mode auto
```

Inspect `results/full_cpu/document.jpg.result/index.html` for detection, the source-projected grid, the dewarped image and final rendering. `summary.json` records successes and per-image errors.

### Geometry for an external OCR system

```bash
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/ocr_cpu \
  --device cpu --max-side 1024 --mode none
```

Pass `results/ocr_cpu/document.jpg.result/dewarp.jpg` to your OCR engine. This selects the same preprocessing stages as the report's OCR comparison; reproducing its scores also requires the benchmark inputs, recognizer settings and evaluator protocol, as documented in the [technical report](https://arxiv.org/abs/2612.14922).

### Appearance only on a flat page

```bash
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/appearance_cpu \
  --device cpu --max-side 1024 --skip-crop --skip-dewarp \
  --mode enhance certificate background photo original
```

The source should already be cropped and flat. DocPriorNet still supplies illumination, finger probabilities and appearance classes; UV remapping is skipped. The output directory contains five mode images, and `final.jpg` copies the first requested mode. For a page that is cropped but still curved, use only `--skip-crop` so dewarping remains enabled.

The equivalent Python call is:

```python
from czur_doc import DocumentPipeline

pipeline = DocumentPipeline.from_pretrained(
    "CZUR-Research/czur_doc_small", device="cpu", threads=4
)
report = pipeline.process(
    "data/document.jpg",
    modes=("enhance", "certificate", "background", "photo", "original"),
    crop=False, dewarp=False, max_side=1024,
)
if report["errors"]:
    raise RuntimeError(report["errors"])
report["images"]["background"].save("background.jpg", quality=95, subsampling=0)
```

For offline use with this repository's configuration and weights present, replace the Hub model ID with `.` and add `--local-files-only` (Python: `local_files_only=True` in `from_pretrained()`).

## Python return values

`DocumentPipeline.from_pretrained()` defaults to **GPU (`device="cuda"`)**. Use `device="cuda:0"` to choose a GPU or `device="cpu"` explicitly for CPU inference. `process()` accepts an image path or directory; it returns a dictionary without writing files by default. Returned images are CPU-resident **RGB `PIL.Image.Image`** objects with 8-bit channels, clipped and rounded before export. Returned pixels are not JPEG-compressed; saved JPEGs can differ slightly because compression is lossy. Convert with `numpy.asarray(image)` when an RGB array is needed.

| Key | Value |
|---|---|
| `final` | For a successful single-file input, the first resolved mode image; for `none`, the dewarped image. `None` for directory inputs, failed inputs or `return_images=False`. |
| `images` | For a successful single-file input, `{mode: image}` for all resolved modes. `auto` resolves to an actual mode name; `none` uses the key `"none"`. Empty for directory inputs, failed inputs or `return_images=False`. |
| `results` | Successful items, each with `input`, `directory`, `seconds`, `final`, `images` and `metadata`. `directory` is relative to the export root, or `None` without export. |
| `errors` | Per-image failures, each containing `input` and `error`. A failed image does not discard other successful batch results. |
| `device`, `precision`, `modes`, `schema` | Run settings and report version. |

Each item's JSON-compatible `metadata` includes classification probabilities, resolved modes, geometry, output dimensions, mask settings and timings. The returned dictionary itself contains PIL objects and is not JSON-serializable; use the metadata or exported JSON files for serialization. Missing input paths, an existing output directory and invalid arguments raise exceptions; image processing failures appear in `errors`.

```python
# In memory, using the default GPU device.
pipeline = DocumentPipeline.from_pretrained("CZUR-Research/czur_doc_small")
result = pipeline.process("data/document.jpg")
if result["errors"]:
    raise RuntimeError(result["errors"])
result["final"].save("restored.jpg", quality=95, subsampling=0)

# Optionally export intermediate images, numerical priors and HTML previews.
result = pipeline.process(
    "data/document.jpg", output="results/debug_document", visualize=True,
)

# Batch results stay associated with their relative input paths.
batch = pipeline.process("data/", modes=("auto",))
for item in batch["results"]:
    print(item["input"], item["final"].size, item["metadata"]["classification"])
print(batch["errors"])
```

Export behavior is explicit:

| Arguments | Disk output |
|---|---|
| `output=None` (default) | None; image results are returned in memory. |
| `output="new_folder"` | Final image, requested mode images and JSON metadata. For `none`, also `dewarp.jpg`. |
| `output="new_folder", visualize=True` | All of the above, plus intermediate images, numerical priors and HTML previews. |

`visualize=True` requires `output`. Each export uses a new directory. Large export batches can set `return_images=False` to retain only metadata in the return value; images are still saved. Existing calls that pass an output directory positionally remain valid; add `visualize=True` to retain their previous full intermediate export behavior.

## Saved results

Exported page images, including the final rendering, per-mode outputs, crops and dewarped previews, use **JPEG quality 95 with 4:4:4 color sampling**. Illumination and mask images remain lossless PNG, and numerical priors remain NPY/NPZ. JPEG encoding happens only when writing files, so model inputs and returned PIL images do not pass through JPEG compression.

CLI calls retain full intermediate export, equivalent to `visualize=True, return_images=False`. Python exports follow the options above. The export root contains the batch `summary.json`; each successful input gets an `<image-name>.result/` subdirectory with `result.json`. With visualization enabled, it also contains `index.html`.

| File | Contents |
|---|---|
| `final.jpg` | First selected mode, or dewarped image when Stage2 is bypassed |
| `enhance.jpg`, `certificate.jpg`, etc. | Requested rendering modes |
| `dewarp.jpg` | Geometry-corrected RGB before Stage2 |
| `detection.jpg` | Detected quadrilateral on the source |
| `source_grid.jpg` | Inverse-UV grid projected onto the source |
| `shadow_full.png` | Aligned illumination at output resolution |
| `finger_full.png` | Aligned finger probability mask |
| `mask.png` | Merged repair input |
| `classification.json` | Appearance probabilities and selected modes |

With visualization enabled, intermediate arrays and source-frame priors are also saved for inspection. Open `index.html` for a visual walkthrough.

## Evaluation scope

The homepage OCR figure evaluates cropping and dewarping without appearance enhancement, under two separately reported evaluator protocols. The RealDAE figure shows selected qualitative enhancement comparisons. Settings and references are provided in the [technical report](https://arxiv.org/abs/2612.14922).
