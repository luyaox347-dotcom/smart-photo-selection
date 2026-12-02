# 成员 C 交接与实验报告

SmartPhotoSelection · 2026 年 11 月 27 日

## 给成员 D 的接入示例

整图使用 A 已校正方向的记录。调用一次批量评分，按完整 `image_id` 与 B 关联。成功分数在 0–10 之间，0 是有效分。失败分在 Python 为 `None`，在 CSV 为空，`error` 保留原因。

```python
from src.aesthetics import evaluate_aesthetics_batch, evaluate_crop_aesthetics
from src.multimodal import LocalQwenReview, review_candidates

aesthetic_rows = evaluate_aesthetics_batch(preprocessing_records)
aesthetic_by_id = {
    row["image_id"]: row["aesthetic_score"]
    for row in aesthetic_rows
    if row["status"] == "success"
}

with LocalQwenReview() as reviewer:
    result = review_candidates(top_ranked_image_paths, complete=reviewer.complete)

crop_rows = evaluate_crop_aesthetics(selected_photo_record, crop_records)
```

把综合分第一的照片路径放在 `top_ranked_image_paths` 第一项，传入同一组最多三张 A 输出的标准化图。复核返回完整原图 ID、理由、状态和错误。成功为 `success`，不可用或输出无效时为 `fallback` 并返回首选，单张为 `skipped`。关掉复核即可直接使用基础结果。处理多组时可在一轮任务中复用 `LocalQwenReview`，退出时会关闭模型进程。

`evaluate_aesthetics(image_path)` 支持一张从未预处理的原图。D 已有 A 的标准化记录时，传给批量接口可保留原 ID，也可以只传一条。裁剪结果用 `crop_id` 识别候选、用 `image_id` 追溯父图，候选读取自身 `image_path`。C 的裁剪分可以和 B 的裁剪画质分对齐。

## 方法与模型

整图评分采用在 AVA 摄影审美数据上训练的 NIMA。由 Inception-ResNet-v2 提取特征，全局平均池化后接十档概率分类头。用档位 1 到 10 对概率加权求期望，再用 `10 × (期望值 − 1) / 9` 映射到项目分值。缩放保持长宽比、短边到 299，随后取中心 299×299，RGB 通道以 0.5 为均值、0.5 为标准差归一化。使用固定权重完成推理，本地照片用于评分与对照。 [NIMA 原论文](https://arxiv.org/abs/1709.05424) · [IQA-PyTorch 实现](https://iqa-pytorch.readthedocs.io/en/latest/_modules/pyiqa/archs/nima_arch.html) · [模型版本和校验](../models/aesthetics/README.md)

候选复核使用 Qwen3-VL-2B-Instruct 的官方 GGUF 权重，语言模型为 Q4_K_M，视觉编码器为 FP16。整组先按 `S = 0.4 × Q + 0.6 × A` 排序。复核只查看前三名照片，最长边缩至 512，顺序打乱，只提供临时编号与图像内容。模型返回所选编号和一句中文理由。代码校验编号后还原为原图 ID。 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) · [llama.cpp 运行版本](https://github.com/ggml-org/llama.cpp/releases/tag/b12774)

## 实测结果

### 原实验回归与耗时

| 项目 | 实测结果 |
| --- | --- |
| A/B/C 回归样例 | 13 个输入与预期状态全部一致。11 张有效图完成评分并成功与 B 关联，损坏 JPEG 和不支持的 BMP 保留失败记录 |
| NIMA 模型 | 54,321,834 个参数，权重 218,027,161 字节。校验权重、初始化模型和加载参数共 1.17 秒 |
| NIMA 单张与批量 | 单张中位 265.7 毫秒，4 张一批中位 980.6 毫秒、吞吐 4.04 张/秒 |
| 同场景 Qwen 验证 | 同一公开照片生成候选。两图首次调用 11.59 秒，含启动。三图复用进程 9.59 秒。两次均返回入选 ID 和可检查的理由 |
| C 的离线测试 | 19 项全部通过，检查失败回退、路径、ID、分数范围及盲测校验 |
| 原项目全量回归 | 49 项通过。另有 3 项 A 的 YuNet 路径用例触发既有的检测器回退，与实施前 A/B 基线的 3 个失败相同 |

NIMA 耗时在 Windows build 26200、Intel Core i7-13650HX、Python 3.10.11、PyTorch 2.9.1 CPU 版下测量，使用四线程。每个批大小预热两次后测五次。计时含张量转化、缩放裁剪、归一化和推理，源图片已提前解码，权重加载单独计时。Qwen 实测使用同机 CPU 八线程。 [耗时明细](../outputs/experiments/member_c/performance.json) · [回归结果](../outputs/experiments/member_c/sample_summary.json)

在禁止网络连接的验证进程中，将横图、竖图、超宽图和方向已校正的照片输入项目实现与 IQA-PyTorch 的 NIMA 参考实现。四张照片的单图概率逐项一致，批量概率最大绝对差为 8.94×10⁻⁸。 [参考实现固定版本](https://github.com/chaofengc/IQA-PyTorch/blob/b8151baa395354ea6f5c854b9f9459c769245a22/pyiqa/archs/nima_arch.py) · [验证记录](../outputs/experiments/member_c/reference_check.json)

### testA 盲测前后对照

每组图片全部作为候选，包括老师给的真值照片。用内容散列给照片分配匿名编号，所有候选经过同一预处理。先保存匿名预测及 SHA-256，再由独立评估命令识别 `GT.jpg`、还原源 ID。20 组共 119 张，B 与 C 均成功评分 119 张。组内并列使用固定匿名编号排序。

| 选片依据 | 首选命中 | 有输出组数 | 所选照片的平均 NIMA 分 |
| --- | ---: | ---: | ---: |
| 仅画质 Q | 8/20（40%） | 20/20 | 3.59 |
| 仅美学 A | 1/20（5%） | 20/20 | 4.36 |
| 综合分 S | 1/20（5%） | 20/20 | 4.33 |
| S 加 Qwen 复核 | 2/20（10%） | 20/20 | 4.07 |

这次 Qwen 复核有效返回 20/20 组，成功用时中位数 5.98 秒/组。它改选了 12 组，其中 2 组由错变对，1 组由对变错，净增 1 组。真实首选进入综合分前三的只有 9/20 组。画质 Q 在本次对照中命中最多，NIMA 给出的美学分与这批组内选片真值有明显差异。报告中的 NIMA 分是模型对选中照片的评分，与老师真值的命中率并列报告。 [逐组对照](../outputs/experiments/member_c/testa_comparison.csv) · [指标汇总](../outputs/experiments/member_c/summary.json)

### 例图和裁剪

| 组别 | 复核前后 | 人工核对 |
| --- | --- | --- |
| A08 · 改对 | 综合分选 `10`，复核选 `GT` | 真值的帆船占画面更大。模型提到船体和帆的细节，该理由能对应照片中的主体差异 |
| A09 · 改错 | 综合分选 `GT`，复核选 `01` | 两张都保留了完整的船帆，选中的 `01` 下方有更多浪花。模型给出的“主体完整度更高”缺少清楚的画面依据 |
| A02 · 首轮漏选 | 综合分选 `10`，复核选 `04` | 真值的帆船位于左侧并保留较多右侧水面。综合分前三为 `10、08、04`，复核看到的是这个候选集合 |

NIMA 的方形中心裁剪会减少长宽比不同的原图可见范围。公开横图从 448×299 的缩放图中取中间 299×299，公开竖图从 299×510 中取中间 299×299。这个限制在以构图差异为主的组内选片中尤其值得检查。 [横图模型输入](../outputs/experiments/member_c/nima_input_landscape.png) · [竖图模型输入](../outputs/experiments/member_c/nima_input_portrait.png)

裁剪另用 A01 的复核选片 `07` 做验证。原图候选及两种中心裁剪共 3 个结果，`crop_id` 各自唯一，父图 ID 均为 `A01__07__4235b012`。整图美学分约 3.280，两个中心裁剪约 3.244 和 3.308。A 的人脸检测进入 Windows 中文路径下的既有回退，裁剪结果是原图和中心裁剪。 [裁剪逐项结果](../outputs/experiments/member_c/crop_aesthetics.csv)

## 实验文件

| 文件 | 内容 |
| --- | --- |
| [aesthetics.csv](../outputs/experiments/member_c/aesthetics.csv) | 回归样例逐张美学分、B 的画质分、完整 ID 和失败原因 |
| [testa_scores.csv](../outputs/experiments/member_c/testa_scores.csv) | 119 张匿名候选的画质分、美学分与综合分 |
| [testa_predictions.csv](../outputs/experiments/member_c/testa_predictions.csv) 和 [校验记录](../outputs/experiments/member_c/testa_predictions.json) | 20 组匿名预测、候选、理由、固定配置与 SHA-256 |
| [testa_comparison.csv](../outputs/experiments/member_c/testa_comparison.csv) 和 [summary.json](../outputs/experiments/member_c/summary.json) | 真值对照、四种方法命中率、候选召回、复核成功和用时 |

## 在另一台电脑上复现

解压后打开[快速开始](../先读我.txt)和[跨电脑运行与集成](member_C_integration.md)。历史结果在 `outputs/experiments/member_c/`，本机新运行结果写到 `results/`。交接版本加入 OpenCV 中文路径兼容修复，原实验的评分和统计保留供对照。
