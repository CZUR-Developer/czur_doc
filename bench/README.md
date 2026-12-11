# OCR Benchmark

## Wild_OmniDocBench Evaluation

1. Download the Wild_OmniDocBench dataset to the `./data` directory.

2. From the project root directory, run the following command to crop and flatten the Wild_OmniDocBench images:

```bash
    python -m czur_doc \
        --model "$project_root" \
        --input "path/to/Wild_OmniDocBench/images" --output "path/to/output" \
        --device cuda:0 --modes none
```

3. For each model in the `./models` directory, run `bash setup_env.sh` to set up the inference environment. Then use `infer_directory.sh` to run inference on both the original Wild_OmniDocBench images and the images processed by `czur_doc`.

   Note: After cloning [Xiaomi-OCR-0](https://github.com/xiaomi-research/Xiaomi-OCR-0) locally, swap the order of the `"text"` and `"image_url"` entries in the `messages` argument used by the `infer_one` inference function in `Xiaomi-OCR-0/evaluation_pipeline/e2e_img2md.py`, placing `"image_url"` first. Also increase `MAX_IMAGE_EDGE`, the limit on the length of the image's longest edge, in `Xiaomi-OCR-0/evaluation_pipeline/cropping.py`.

4. Calculate the evaluation metrics using the [OmniDocBench v1_5 branch](https://github.com/opendatalab/OmniDocBench/tree/v1_5) and the [OmniDocBench main branch](https://github.com/opendatalab/OmniDocBench/tree/main).
