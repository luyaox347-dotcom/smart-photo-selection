# 成员 C 跨电脑运行与集成

## 直接运行

**Windows 10/11 x64** 使用离线版。全部解压后双击 `start_member_c.cmd`，选择 **1 自检** 或 **2 运行 testA**。自检会加载随包示例和真实权重。运行使用 CPU，可在任意有写权限的位置解压，输出位于本次 `results/` 子目录。

**源码安装** 适用于 Windows x64 或 Apple Silicon 原生 arm64 环境。用 Python 3.10 创建项目独立环境，脚本从固定版本发布页取权重和本机运行包，并核验文件大小与 SHA-256。已下载的同一份权重会在校验后复用。

Windows 源码版

```powershell
py -3.10 -X utf8 scripts/setup_member_c.py
.\start_member_c.cmd
```

Apple Silicon 原生 arm64 源码版

```bash
python3.10 -X utf8 scripts/setup_member_c.py
.venv/bin/python -I -B -X utf8 scripts/member_c_handoff.py
```

只接入美学分时，安装命令加 `--without-review`，再使用各平台准备好的 Python 运行 `scripts/member_c_handoff.py --self-test --without-review`。首次安装依赖、模型和运行包需要联网。模型的固定修订、文件名及下载地址见[模型清单](../models/aesthetics/README.md)。

## 接入组内项目

| 接入内容 | 需要的文件或约定 |
| --- | --- |
| C 的两个模块 | 将 `src/aesthetics.py`、`src/multimodal.py` 合入团队项目，保留当前 A/B 版本 |
| Python 依赖 | 将 `torch==2.9.1`、`torchvision==0.24.1`、`timm==1.0.19` 加到团队依赖。Windows 优先使用官方 CPU wheel |
| 现有 A/B 接口 | A 的 `preprocess_images` 返回标准化记录，B 的 `evaluate_quality_batch` 使用同一批记录。按完整 `image_id` 合并 C 结果 |
| 中文项目路径 | 如团队分支仍用文件名打开 OpenCV 模型，合并 [Windows 路径修复](../patches/windows-unicode-model-paths.patch) 或参照包内 `src/cropping.py`。默认安装用 OpenCV 4.13 或以上 |
| 测试 | 接入 `tests/test_aesthetics.py`、`tests/test_multimodal.py`。如一并采用实验脚本和路径修复，保留相应的额外测试 |
| 模型目录 | 可以使用默认项目相对路径。也可用环境变量 `SMARTPHOTO_NIMA_WEIGHTS`、`SMARTPHOTO_VLM_MODEL_DIR`、`SMARTPHOTO_LLAMA_SERVER` 指向交接包内的文件 |

默认 NIMA 权重在 `models/aesthetics/`，Qwen 两份权重在 `models/vlm/`，运行包安装于 `.run/llama/`。维护团队仓库时提交代码、依赖与模型清单，模型资源和本机运行环境随交接包交付。

```python
from src.aesthetics import evaluate_aesthetics_batch, evaluate_crop_aesthetics
from src.multimodal import LocalQwenReview, review_candidates
from src.preprocessing import preprocess_images
from src.quality import evaluate_quality_batch

items = preprocess_images(original_paths, group_id=group_id, output_dir=work_dir)
quality_by_id = {
    row["image_id"]: row for row in evaluate_quality_batch(items)
    if row["status"] == "success"
}
candidates = []
for photo, aesthetic in zip(items, evaluate_aesthetics_batch(items)):
    quality = quality_by_id.get(aesthetic["image_id"])
    if aesthetic["status"] == "success" and quality is not None:
        score = 0.4 * quality["quality_score"] + 0.6 * aesthetic["aesthetic_score"]
        candidates.append((score, photo["image_id"], photo["image_path"]))
candidates.sort(key=lambda row: (-row[0], row[1]))

with LocalQwenReview() as review:
    result = review_candidates([row[2] for row in candidates[:3]], complete=review.complete)
```

存在评分失败时，单行分数为 `None`，可以根据 `status` 和 `error` 向界面回传原因。复核状态 `fallback` 返回传入的第一名，`skipped` 返回唯一候选，`error` 表示当前没有可用原图。按源文件 ID 输出时，从 A 的记录按完整 `image_id` 找到 `source_id`。裁剪用 `evaluate_crop_aesthetics(parent_record, crop_records)`，按 `crop_id` 合并裁剪分。

## 交接验收

- 自检看到正常样例 **11 张成功**、两个异常输入按预期拒绝。完整自检还要看到 **两次 Qwen 复核成功**。
- testA 选择包含组目录的总目录，程序写出匿名预测并对照每组 `GT.jpg`。`results/testa-…/testa_comparison.csv` 是逐组明细，`summary.json` 是本机这次运行的指标。
- 输入课程 testB 时，由系统流程调用同一评分和复核接口，使用 A 的 `source_id` 导出最终选片。带真值的 testA 对照入口用于 testA。
- 遇到依赖 DLL 加载提示时，检查是否完整解压并按微软页面安装 x64 运行库。复核失败可查看本次结果目录内 `work/` 的 llama.cpp 日志。 [微软 Visual C++ 运行库](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
