# Inference weights

- `crop.safetensors`: optional four-corner YOLO detector.
- `stage1.safetensors`: DocPriorNet — inverse UV, illumination, finger segmentation and seven-class appearance classification (33.47M parameters).
- `stage2.safetensors`: CMUNet — mode-conditioned restoration with coarse-scale sparse experts (20.17M parameters).

Floating-point tensors use FP32 Safetensors. Architecture and checksums are recorded in the root `config.json`. These files contain inference tensors without optimizer or training state. See the [homepage](../README.md) for usage and the [inference guide](../docs/INFERENCE.md) for the pipeline. CZUR model weights use Apache-2.0; third-party detection code retains its [license terms](../LICENSES/README.md).
