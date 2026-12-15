# 成员 B 画质优化审查与复现

## 基线与数据

2026-12-14，在 `member-b/quality-optimization` 上从 `40365b70fc5d30fcde1ab6764bdff695e80ed66b` 开始。复用 E 盘已有 Python 3.12.5 环境，OpenCV 4.14.0、NumPy 2.5.5、Pillow 13.0.0。CPU 为 i7-14650HX（24 逻辑线程），机器配有 RTX 4050 Laptop GPU（6141 MiB）。本实验的 OpenCV 使用单 CPU 线程。默认 Python 缺少 OpenCV，复用环境下原始全量测试 59 项通过；Windows 下需让 Python 自建的临时子目录可访问。

`data/selection_v2` 提供训练目录 20 组、93 张照片和 20 条人工标注。官方开发、测试目录均为空，仓库中的人工模板没有真实记录。以种子 20261214 对现有组划出 12 组训练、8 组探索性开发；保持同组照片在同一分区。检查组 ID、文件 SHA-256、方向校正后 RGB 像素 SHA-256、水平和垂直 dHash（合计 128 位，汉明距离不大于 10 标记）。跨探索性分区没有命中这些条件的记录；相同场景经过大幅构图变化仍可能漏检。历史文档已有 testA 多策略对照，testA 属于已见过结果的基准，新独立评估应另外准备未参与选择的新场景组。

## MPO 预处理审查

实际数据中有 4 张后缀为 JPG 的 MPO，Pillow 可解码首帧。当前提交的 `preprocess_images` 真实格式白名单只有 JPEG 和 PNG，会把 MPO 标记为失败；B 的原图独立入口也有相同限制。pipeline 在 A 预处理成功后才交给 B。完整接入需要 A 明确接受 MPO 首帧，并验证 EXIF、原字节摘要和单输出副本。该改动需要确认跨模块范围。用于算法对照的候选和失败记录固定为原始基线，MPO 重测应单列。

## 分阶段方案

- E00 固定候选、A 的标准化副本和 D 的纯画质排序，保存逐图分数、失败和逐组首选。最高分同分沿用 D 的 ID 决胜，人工并列第一接受任一成员。
- E01 保留默认 Laplacian 测量，只替换硬截断曲线。另测 Tenengrad、尺度和噪声敏感性。
- E02 保留默认映射，复用已有 YuNet 和显著区域检测，比较全局与主体区域的混合清晰度，检测无有效区域时回到全局。
- E03 按完整严格排序和并列层级拟合非负三项权重。当前拒选原因包含出画、遮挡、构图偏好与个别模糊，单独统计拒选误选，权重学习只使用明确排名。人工首选也包含构图和表情信息，画质项的监督信号有限。
- E04、E05 在同一开发组比较有希望的组合及移除单项后的结果。绝对命中差异按组核查。在独立测试集到位后，只评估冻结方案与基线。

## E00 实测

| 分区 | 候选/成功 | 命中 | 清晰度满分 | 首位同分组 | 成对准确率 | Kendall tau-b | 每张成功图读图及评分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 探索训练 | 56/56 | 5/12 | 24/56 | 0/12 | 64.84% | 0.297 | 224.23 ms |
| 探索开发 | 37/33 | 2/8 | 21/33 | 0/8 | 57.14% | 0.141 | 226.83 ms |

开发分区清晰度原始方差中位数 1457.73，第 75 百分位 2349.31。现有代码在 1000 处截断、然后取对数，因而无法区分所有超过 1000 的清晰度原始指标。共 45/89 张成功图满分（50.56%）。原有 312 张统计对应的数据版本未找到。

```powershell
$py = 'python'
& $py -B -m pytest -q -p no:cacheprovider --basetemp=outputs/experiments/member_b_quality/pytest-baseline-native
& $py -B scripts/run_quality_experiment.py --real-dir data/sample/real_cases --output-dir outputs/experiments/member_b_quality/baseline/controlled-native --warmup 2 --repeats 6
& $py -B scripts/evaluate_member_b_quality.py data/selection_v2 outputs/experiments/member_b_quality/baseline/selection-v2
```

## 开发集对照与消融

开发集固定 37 张、8 组。各方案成功评分 33 张，均有 4 张 MPO 经现有 A 预处理失败。组数包含人工首选无法评分的组，缺失首选按未命中记录。评分同分的统计容差为 `1e-9`，Top-1 同分时沿用现有排序的 ID 顺序。严格人工偏好遇模型同分计半分；Kendall tau-b 汇总组内可比较对并计入人工和模型的单侧并列。拒选与可用的失败记录单列。共 49 对可评估的严格人工偏好。

| 实验 | 命中 | Top-1 | 清晰度满分 | 成对准确率 | Kendall tau-b | 单张读图及评分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E00 原始 | 2/8 | 25.0% | 21/33 | 57.14% | 0.141 | 226.83 ms |
| E01 软映射 | 4/8 | 50.0% | 0/33 | 61.22% | 0.222 | 230.42 ms |
| E02 主体 | 2/8 | 25.0% | 21/33 | 55.10% | 0.101 | 247.09 ms |
| E03 排序学习 | 3/8 | 37.5% | 21/33 | 59.18% | 0.182 | 223.44 ms |
| E04 软映射、主体、排序学习 | 4/8 | 50.0% | 0/33 | 59.18% | 0.182 | 特征缓存 |
| E05 去掉权重学习 | 3/8 | 37.5% | 0/33 | 57.14% | 0.141 | 特征缓存 |
| E05 去掉软映射 | 2/8 | 25.0% | 21/33 | 55.10% | 0.101 | 特征缓存 |
| E05 去掉主体 | 4/8 | 50.0% | 0/33 | 59.18% | 0.182 | 特征缓存 |

所有配置整图总分首位同分率均为 0/8，58 对成功候选中整图总分同分率为 0/58。E01 的清晰度满分比例从 63.64% 降至 0%，同时实际改对两组。单次 E00 开发运行含 A 预处理共 39.61 秒；复用同一标准化文件后，E01、E02、E03 实际耗时分别为 7.65、8.20、7.42 秒，基线总时长包含不同阶段。单张时长仅含成功图的 B 读图和计算。E01 与 E00 的单张时长差约 3.58 ms，单次样本不足以判定稳定的耗时差异。E04/E05 复用了已测特征，仅比较分值及排序。实验无新增依赖。

### 实现及结果解释

- **E01** 将清晰度映射改为 `10 × √(x) / (√(x) + 0.25 × √(1000))`，其中 `x` 为非负的 Laplacian 方差。参考点 1000 对应 8 分，高值继续单调上升，曝光、对比度和三项权重继续用 E00 的定义。评分默认值保留原映射，待独立验证候选选用 E01。
- **E02** 在整图清晰度评估尺度上，复用 A 的 YuNet、级联兼容路径和显著性中心。有效人脸时测最大脸框，无脸时测显著中心附近半宽半高区域，启发式回退时采用全局。局部分和全局分各占清晰度的一半。开发 33 张全部走显著性路径，真实人脸路径的收益未测得。主体方案增加约 20 ms/张且成对排序退化，当前权重不建议上线。
- **E03** 训练使用 12 组 91 对严格偏好。模型用三项非负权重，步长 0.05 的单纯形网格搜索，按组平均 logistic 损失，增加 0.25 倍的基线权重平方距离惩罚。已列为并列的照片进入对称等分损失。唯一人工并列组落在开发分区，训练中实际没有并列对；并列逻辑用独立的小样例测试。E03 权重为 `(0.45, 0.40, 0.15)`，E04 为 `(0.40, 0.40, 0.20)`。E03 有单组改善；E04 与 E01 首选完全相同，成对准确率较低。
- **MPO** B 的独立原图入口现在可读 JPG/MPO 首帧并保留 EXIF 定向和原字节摘要，4 张实际文件均成功。A 的预处理仍拒绝这 4 张，失败集中在同一开发组，且人工首选也在其中。因此该组无法命中，算法对照保留相同失败条件。兼容性测试另覆盖透明图、小图、不同格式、损坏文件和 EXIF。

### 典型失败与局部特征诊断

- E01 改对两组，无已命中组退化。一组由有边缘干扰的候选切换到人工首选，清晰纹理在旧映射中被压平。另一组人物场景从非首选候选切换到人工认为脸和手较清楚的首选。
- 舞台组的现有来图中，四种方案仍选中人工指出主体边缘偏软的候选。该组的人工首选因 MPO 被 A 拒绝，因此不能把失败归因于画质映射。另一组玻璃重影与一组构图取舍仍未解决。开发集没有单独的全候选主体模糊标签，能确认的上述误选在 E00–E05 中各出现一次，无法估计整体误选率。各方案均未选中开发组中人工明确拒选的候选。
- 受控测试中，主体模糊与仅背景模糊的全局 Laplacian 方差同为 3064.50；预先给定主体区域后，两者的局部 Laplacian 方差分别为 25.53 和 6074.83。区域识别是实际数据中的难点。
- 对同一个棋盘图，Laplacian 方差从清晰时 6133.12 降至虚焦时 24.52，加噪后升至 11552.41。Tenengrad 对同一噪声例也从 4446.72 升至 18155.20，仍低于清晰时的 64215.09。运动模糊在两种梯度指标上的相对强度不同，暗化、剪切与重采样也改变了两者。该受控样本不足以选用 Tenengrad 或改变生产尺度。

## 文件、运行及验收

| 文件 | 函数与职责 |
| --- | --- |
| `config/quality.py` | `QualityConfig.__post_init__` 校验可选软映射与主体权重 |
| `src/quality.py` | `_read_image` 读 MPO 首帧，`_normalized_sharpness`、`score_quality_metrics` 计算新曲线，`_subject_sharpness`、`_measure_image`、`_evaluate` 计算及输出局部指标，`evaluate_quality` 保持原入口 |
| `scripts/evaluate_member_b_quality.py` | `inventory`、`audit`、`split_for_exploration`、`read_labels`、`collect`、`evaluate`、`write_json`、`main` 管理候选、标签、泄漏筛查、基线和冻结评估 |
| `scripts/run_member_b_optimization.py` | `baseline_rows`、`score_existing`、`rescore`、`fit_weights`、`save`、`run` 固定候选、拟合权重、执行对照消融并保存逐组错误 |
| `scripts/diagnose_member_b_quality.py` | `features`、`controlled`、`write_csv`、`main` 检查两种梯度特征与实际 MPO |
| `tests/test_quality.py` | 验证软映射、局部清晰度与回退、MPO 首帧、并列与拒选训练语义 |
| `.gitignore` | 忽略本次实验输出和逐图明细 |

```powershell
$py = 'python'
$local = 'outputs/experiments/member_b_quality'
& $py -B scripts/run_member_b_optimization.py data/selection_v2 "$local/baseline/selection-v2" "$local/E01-E05"
& $py -B scripts/diagnose_member_b_quality.py data/selection_v2 "$local/baseline/selection-v2" "$local/diagnostics"
& $py -B -m pytest -q -p no:cacheprovider --basetemp="$local/pytest-verified"
# 在新采集或经确认未参与选择的独立场景上运行，使用新的输出目录。
& $py -B scripts/evaluate_member_b_quality.py data/independent_selection "$local/independent-test" --frozen-config "$local/E01-E05/E01/summary.json"
```

验收状态为全量 63 项测试通过；真实 pipeline 完成纯画质推荐和裁剪打分；本地 Streamlit 模拟上传和评分表检查通过。当前缺少 NIMA 权重，真实美学联评未实测。E01 的 25 个百分点仅来自 8 组探索性开发集，独立测试提升未知。建议先补充场景级独立数据、由人工复核组间重叠，再一次性评估 E00 与冻结 E01，并保留逐组变化供检查。
