<h2 align="center">CzurDoc: A Two-Stage Multitask Pipeline for Document<br>Rectification and Mode-Conditioned Enhancement</h2>

<p align="center">面向下游 OCR、阅读与留存的文档影像预处理。</p>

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

<p align="center">📝 <a href="https://arxiv.org/abs/2612.14922"><strong>技术报告 · arXiv:2612.14922</strong></a></p>

<p align="center"><a href="https://c.czur.com/m/a/3SaFJbLeWk">CZUR Image+ 软件支持：即将上线</a></p>

<p align="center">
  <a href="README.md">English</a> · <a href="README_zh.md">简体中文</a>
</p>

CzurDoc 是两阶段多任务文档处理流水线。**DocPriorNet** 在 512 × 512 输入上联合预测几何、光照、手指掩膜与外观类别；**CMUNet** 通过共享处理、模式条件调制和粗尺度稀疏专家支持不同成像目标。可选 YOLO 四点检测位于这两个阶段之前。

- **从原图展平采样：** UV 场引导原图取像素，检测框外仍有效的原图区域也可参与采样。
- **按用途选择外观：** 支持自动选择，也可指定普通增强、证件票据、去底色、照片和原色模式。
- **逐步检查处理结果：** 导出检测框、原图 UV 网格、光照、掩膜和 HTML 预览；手指修复可选开启。

本仓库提供 **Small** 版本推理，配套[技术报告已在 arXiv 发布](https://arxiv.org/abs/2612.14922)。

[OCR 提升](#ocr-提升) · [完整流水线](#从拍摄图到最终页面) · [外观增强对比](#外观增强对比) · [快速开始](#快速开始)

## OCR 提升

在 Wild-OmniDocBench 的所述评测协议下，CzurDoc 裁剪与展平提升了受测 OCR 系统的总体分数。**这组比较未开启外观增强。** CzurDoc 为外部 OCR 系统提供图像预处理，本身不识别文字。

[![CzurDoc 裁剪展平前后的 OCR 总体分数](docs/assets/ocr_overview.png)](docs/assets/ocr_overview.png)

*上、下两组分别使用 OmniDocBench v1.6 与 v1.5 评测协议。两种协议分别解读；详细数字和评测设置见[技术报告](https://arxiv.org/abs/2612.14922)。*

## 从拍摄图到最终页面

[![原图、映回原图的 UV 网格、展平图和自动滤镜结果](docs/assets/pipeline_examples.jpg)](docs/assets/pipeline_examples.jpg)

*每列对应一个输入。从上到下依次为原始拍摄图、映回原图的逆向 UV 采样网格、展平图、自动选择滤镜后的最终图。最后两行分别体现几何校正与外观处理的作用。*

DocPriorNet 的四个任务共享同一 Backbone：逆向 UV 预测、光照估计、手指分割和七类外观分类。UV 场对齐原图 RGB、光照和掩膜，再由 CMUNet 按模式恢复。DocPriorNet 与 CMUNet 分别包含 **33.47M** 和 **20.17M** 参数，合计 53.64M，不包含裁剪检测器。

[架构与推理细节（英文）](docs/INFERENCE.md)

## 外观增强对比

点击任一对比图可查看原尺寸图片。

[![RealDAE 测试样例上的外观增强定性比较](docs/assets/appearance_comparison.jpg)](docs/assets/appearance_comparison.jpg)

*选取 RealDAE 测试样例，对比 CzurDoc、DocProj、UDoc-GAN、GCDRNet、DocRes 及数据集参考图。CzurDoc 未使用 RealDAE 训练集训练，这些图展示未见数据集上的外观表现。此处比较不同增强方法；上方流水线图展示的是自动选定滤镜的结果。*

## 快速开始

需要 Python 3.10+。先安装适合 CPU / CUDA 环境的 PyTorch 与 torchvision，再从仓库安装推理包：

```bash
git clone https://github.com/CZUR-Developer/czur_doc.git
cd czur_doc
python -m pip install .
```

运行完整流水线，配置和权重会从 Hugging Face 下载：

```bash
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/document
```

默认使用 **CUDA、自动滤镜、白色越界填充，关闭手指修复**。最长边默认不限制，实际可处理尺寸取决于内存／显存。CLI 调用需使用**新的输出目录**；Python API 可选择是否导出。

```bash
# 同一输入输出多种滤镜结果
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/filters \
  --mode enhance certificate background photo

# 启用手指修复
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/repair --use-finger-mask

# 仅裁剪展平，不经过 Stage2
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/dewarp --mode none
```

`--device cpu` 切换到 CPU，默认 4 线程；`--device cuda:0` 指定显卡。也可用 `python -m czur_doc` 调用。输入支持单图或目录。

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

默认设备为 **GPU（`cuda`）**；CPU 推理需要显式指定 `device="cpu"`。`process()` 默认在内存中返回图像，不写文件。单图的 `result["final"]` 是第一个实际输出模式，`result["images"]` 包含所有指定模式。`modes=("none",)` 时返回展平图，模式键为 `"none"`。

需要导出中间结果和 HTML 预览时，指定新的输出目录并开启可视化：

```python
result = pipeline.process(
    "data/document.jpg",
    output="results/python_document",
    visualize=True,
)
```

导出的页面图像采用 **JPEG 质量 95、4:4:4 色彩采样**；mask 保留无损 PNG，返回的 PIL 图像保留未经过 JPEG 压缩的像素。只指定 `output`、不开启 `visualize=True` 时，仅保存最终图、滤镜图和 JSON 元数据。目录输入通过 `result["results"]` 返回每个成功样本，详见[返回值说明](docs/INFERENCE.md#python-return-values)。大批量导出可设 `return_images=False`，避免在内存中保留全部图像。

`from_pretrained()` 也接受本地模型目录，支持 `revision`、`cache_dir`、`token` 和 `local_files_only`。模型代码由本包提供，无需 `trust_remote_code`。`save_pretrained()` 可导出配置与权重；wheel 只含代码，使用时从模型目录或 Hub 另外加载权重。

若当前目录已包含 `config.json` 和 `weights/`，可用 `--model . --local-files-only`，或 `DocumentPipeline.from_pretrained("./", device="cuda", local_files_only=True)`。

## 滤镜与处理选项

### 滤镜模式

| 模式 | 行为 |
|---|---|
| `auto` | 根据预测外观类别自动选择滤镜 |
| `enhance` | 普通文档增强 |
| `certificate` | 证件、证书与票据 |
| `background` | 去除纸张底色，形成干净的阅读背景 |
| `photo` | 照片恢复 |
| `original` | 原色输出，可结合掩膜修复 |
| `none` | 仅裁剪展平，跳过 Stage2 |

自动映射：类别 0 → `background`，类别 1–2 → `certificate`，类别 3–6 → `enhance`。照片与原色模式可手动指定。

### 仅做滤镜增强

对于已裁剪、已展平的页面，可跳过两个几何步骤，一次比较五种滤镜：

```bash
czur-doc --model CZUR-Research/czur_doc_small \
  --input data/document.jpg --output results/appearance_only \
  --skip-crop --skip-dewarp \
  --mode enhance certificate background photo original
```

DocPriorNet 仍预测光照、手指概率与外观类别。每个指定模式分别保存一张结果图；`final.jpg` 对应第一个指定模式，此例为 `enhance`。打开 `results/appearance_only/document.jpg.result/index.html` 可集中查看各模式。

### 尺寸、填充与修复

- **分辨率：** 默认保持裁剪图宽高比及像素尺寸。`--max-side 4096` 可限制最长边，不放大小图；省略或设为 `0` 表示不限制，Python 对应 `max_side=None`。
- **越界填充：** `--fill white` 为默认纯白（RGB 255），另可选 `shadow`、`replicate` 或 `black`。仅超出完整原图的位置需要填充，检测四边形外仍可取原图真实像素。
- **修复：** `--use-finger-mask` 启用预测手指掩膜。外部 `--mask` 必须与最终 `dewarp.jpg` 同尺寸、同坐标。遮挡修复生成合理的补全结果。OOB 越界区域按所选策略填充，不自动加入修复 mask；未开启手指修复且未提供外部 mask 时，修复 mask 全零。
- **部分流程：** 已裁剪输入可用 `--skip-crop`；`--skip-dewarp` 跳过 UV 展平，保留光照、手指与外观预测。

Stage2 继续处理展平图及合并后的修复区域。`--mode none` 可单独查看几何校正与填充结果。掩膜对齐和输出文件详见[推理指南](docs/INFERENCE.md)。

## 模型文件与输出

| 路径 | 内容 |
|---|---|
| `config.json` | 推理结构、类别映射和权重校验值 |
| `weights/` | 裁剪、DocPriorNet 与 CMUNet Safetensors 权重 |
| `czur_doc/` | Python 接口和命令行实现 |
| `data/` | 示例输入 |
| `docs/` | 配图和推理指南 |

CLI 调用和开启 `visualize=True` 的 Python 调用保存最终图、指定滤镜图、检测框、原图 UV 网格、光照与掩膜、分类概率、JSON 结果及逐图 HTML 预览。主要文件名见[推理指南](docs/INFERENCE.md#saved-results)。

## 技术报告与后续版本

**技术报告：[arXiv:2612.14922](https://arxiv.org/abs/2612.14922)。**欢迎通过项目仓库反馈建议与失败案例。后续将扩展评测和应用覆盖，未来也可能发布更小、更适合端侧部署的 `czur_doc_tiny`。

## 引用

如果本项目对你的研究或应用有帮助，欢迎引用技术报告：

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

## 许可

CZUR 自有代码和模型权重采用 [Apache License 2.0](LICENSE)。YOLO 检测组件包含适用 AGPL-3.0 的第三方代码，保留其许可要求，详见[第三方许可](LICENSES/README.md)。
