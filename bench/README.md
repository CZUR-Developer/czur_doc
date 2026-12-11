# OCR bench

## Wild_OmniDocBench评测

1、下载Wild_OmniDocBench数据集到./data目录下；

2、在项目根目录使用
```
    python -m czur_doc \
        --model "$project_root" \
        --input "Wild_OmniDocBench图片目录" --output "输出目录" \
        --device cuda:0 --modes none
```
对Wild_OmniDocBench数据做裁剪+展平处理；

3、对于./models目录下的每个模型，运行bash setup_env.sh安装推理环境，使用infer_directory.sh推理Wild_OmniDocBench数据集图片和czur_doc处理后的图片；

注：Xiaomi-OCR-0从[https://github.com/xiaomi-research/Xiaomi-OCR-0](https://github.com/xiaomi-research/Xiaomi-OCR-0)克隆到本地以后，把Xiaomi-OCR-0/evaluation_pipeline/e2e_img2md.py文件中执行推理的函数infer_one的messages参数中的"text"和"image_url"调换顺序，"image_url"放在前面，并把Xiaomi-OCR-0/evaluation_pipeline/cropping.py中的图像长边约束MAX_IMAGE_EDGE放大；

4、使用[OmniDocBench v1_5分支](https://github.com/opendatalab/OmniDocBench/tree/v1_5)和[OmniDocBench main分支](https://github.com/opendatalab/OmniDocBench/tree/main)计算指标。
