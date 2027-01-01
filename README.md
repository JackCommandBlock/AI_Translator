# AI 字幕翻译流水线

输入原始视频和 UTF-8 ASS。输出独立的 `translated.ass`，保留事件顺序、时间轴、注释、原样式行和人工标签。默认本地检测、识别、取色和定位。在线模式继续使用 OpenAI 兼容服务完成原文冲突消解、上下文纠错、术语表翻译和压缩。

## 安装与模型准备

使用 Python 3.11+，将 FFmpeg 和 ffprobe 加入 PATH。在项目根目录执行以下命令。首次准备模型需要联网，推理过程不会自动下载 OCR 权重。

```bash
python -m pip install -r requirements.txt
python -m ocr.prepare
python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"
```

默认目录为 `models/ocr/`。准备脚本按 SHA256 验证文件，遇到同名不同内容时停止。可通过 `--dir` 另选目录，通过 `--no-backup` 跳过备用模型。离线机器可复制准备好的权重，并将 `asr_model_size` 指向本地 faster-whisper 模型目录，或用 `--no-asr` 关闭语音识别。

| 文件 | 来源和用途 |
|---|---|
| det.onnx | [PP-OCRv4 DB 检测](https://huggingface.co/SWHL/RapidOCR/blob/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx)，BGR，按通道均值与标准差归一化 |
| rec.onnx | [PP-OCRv5 mobile](https://huggingface.co/pitapo/rapidocr/blob/main/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile_infer.onnx)，主识别 |
| backup.onnx | [PP-OCRv5 server](https://huggingface.co/pitapo/rapidocr/blob/main/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_server_infer.onnx)，低分或异常时复核 |

以上 ONNX 来源标注 Apache-2.0。两个识别权重均支持日文，实测输入为动态批次、3 通道 BGR、高 48、动态宽，归一化至 [-1,1]。CTC 共 18,385 类，首类为 blank，内置 18,383 个字符，末类为空格。替换兼容模型时可提供同名 UTF-8 .txt 字典，每行一字符，排除 blank 和末尾空格。字典长度、顺序必须与权重一致。模型路径和校验值见 [ocr/prepare.py](ocr/prepare.py)。

默认安装 CPU 版 ONNX Runtime。需要加速时在独立环境中用 `onnxruntime-gpu` 或 Windows 的 `onnxruntime-directml` 替换 `onnxruntime`，只保留其中一种。自动选择依次尝试 CUDA、DirectML 和 CPU，实际会话后端见日志。ASR 独立通过 CTranslate2 选择设备，Windows 缺少 cuBLAS 时可安装 `nvidia-cublas-cu12`。

## 运行

```bash
python main.py --video sample.mp4 --ass sample.ass --no-translate --positioning --work-dir work/demo --out work/demo/translated.ass
python main.py --video sample.mp4 --ass sample.ass --out translated.ass
python main.py --help
python -m unittest discover -s tests -v
```

- 首次运行会从 `config.example.py` 创建 `config.py`。保留已有配置，缺失的视觉选项由 [settings.py](settings.py) 补齐。旧版 auto 和已移除的本地后端名称统一映射到 local。旧配置若显式关闭定位，使用 `--positioning` 开启。
- 默认启用翻译。设置 `api_base_url`、`model`、`api_key` 或用环境变量 `AI_TRANSLATOR_API_KEY` 覆盖密钥。用 `glossary_path` 或 `glossary_dir` 与 `glossary_name` 指定术语表。
- `--no-translate` 输出原文，保留已有 ASS 正文，不调用文本大模型。仅显式 `--ocr-backend llm` 会把画面交给视觉服务，即使关闭翻译也需要密钥。本地缺权重会报告具体路径。
- `--ocr-preset fast|balanced|high_quality` 控制检测长边和复核范围。`--ocr-device auto|cpu|cuda|directml` 和 `--ocr-model-dir` 控制推理设备及权重。支持 `--no-ocr`、`--no-asr`、`--no-color-correction`、`--no-positioning`、`--positioning-gap 0.012`。可用 `--config` 传入 JSON 或 key=value 文件。
- 默认保护人工位置。`--force-positioning` 允许替换静态位置和对齐标签。移动、绘图、变换和卡拉 OK 等特殊效果仍受保护。无安全位置时保留原布局。按字体度量估算边界，字体不可用时按字符宽度估算，复杂效果需要人工检查。

## 字幕定位与颜色纠正

在 `config.py` 的「模块开关」处独立设置这两项，默认均为 `True`。

| 配置项 | 设为 `False` 的效果 |
|---|---|
| `enable_positioning` | 保留原有位置和人工定位标签，跳过自动定位和自动排版换行 |
| `enable_color_correction` | 保留原样式和颜色标签，不新增样式或描边标签。匹配轨道时仍可使用颜色信息 |

命令行参数优先于 `--config` 指定的配置文件，后者优先于 `config.py`。例如，临时只启用定位可用 `python main.py --positioning --no-color-correction`。

开启颜色纠正后，程序分别从代表帧估计字芯和紧贴字芯的描边，优先复用两种颜色都匹配的正文样式。白字彩边按白色字芯和彩色描边处理。若有双层边框，只纠正内层。

描边至少需要两个不同视频帧支持，置信度须达到 `color_min_confidence` 且不低于 0.75。所选样式的描边与实测值色差 ΔE76 不超过 10 时保留，超过 10 且不超过 15 时留待复核。超过 15 且文字对比度足够时，复制所选样式，仅替换名称和 `OutlineColour` 的 RGB，保留原主色、透明度、描边宽度和阴影。相同基础样式下的相近描边共用新样式。主色和描边均需新建时，从未定义模板直接生成最终配色。程序不自动添加行内 `\3c` 标签。已有手工颜色或描边标签、动态变色和匹配歧义的事件保留原设置。

每行的两种 RGB、色差、置信度和处理方式可在 `color_corrections.json` 和 `review.md` 中查看。

下面三个参数按 ASS 画布尺寸计算，可在 `config.py` 中调整。

| 参数 | 默认值 | 作用 |
|---|---:|---|
| positioning_center_tolerance | 0.15 | 普通字幕中心距画面中线不超过画宽 15% 时优先居中。场景字和音效字最多吸附 5% |
| positioning_x_tolerance | 0.01 | 同行稳定对白、旁白和注释在画宽 1% 内优先共用横坐标 |
| positioning_row_tolerance | 0.01 | 画高 1% 内的稳定字幕行优先复用纵坐标 |

定位时会检查共用坐标是否越界或碰撞。若定位对齐方式与最终 ASS 样式一致，只写入 `\pos`，存在差异时才添加 `\an`。已有人工定位默认保留。

## 数据与审核

帧按 ASS 事件时长采样并合并去重，时间由帧号与视频 FPS 推算，适用于恒定帧率。每个轨道选取最多 5 张代表图。全局分配同时约束事件及其观测，定位仅采用事件内已绑定的观测。颜色按 CIE Lab ΔE76 匹配正文样式，保护特殊样式和行内覆盖。新主色从指定的未定义模板复制，仅改描边时从主色已匹配的样式复制。输出先在临时文件中重新解析并校验。

每个视频建议单独指定 `--work-dir`。第 3 版阶段签名涵盖视频、时间轴、代码、权重及相关选项。更换识别权重复用检测和追踪，调整颜色阈值复用 OCR，修改定位间距复用原文与译文。布局每次根据实际正文、样式和 PlayRes 计算。`--refresh` 忽略缓存。旧版 JSON 不会被当作新结构加载。

| 阶段 | 工作目录文件 |
|---|---|
| 检测、追踪 | detections.json、visual_tracks.json、selected_crops/ |
| 识别、分类 | ocr_candidates.json、recognized_tracks.json、outline_samples.json、track_colors.json、track_classification.json |
| 对齐、原文、翻译 | asr.json、matched.json、original.json、original_corrected.json、translated.json |
| 样式与定位 | style_palette.json、color_corrections.json、generated_styles.json、positions.json |
| 交付检查 | quality_report.json、review.md |

检测文件记录解码色。轨道和样式决策使用视频色彩矩阵校正后的颜色。审核报告中事件 ID 从 0 开始，跳动指标为近邻同锚点字幕纵向位移超过画高 2.8% 的次数，碰撞和越界为几何估算。日志默认写入 `logs/pipeline.log`。工作目录包含原视频裁剪、语音和字幕，请妥善保存。
