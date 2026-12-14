# 成员 B 最终交付与答辩说明

## 冻结版本

`config/member_b_frozen.json` 是可切换清单。它记录归一化、内部权重、两种噪声融合和五个原始 E03 折的完整配置。冻结入口为 `src/member_b_frozen.py` 的 `load_frozen_candidates()` 与 `score_frozen_batch()`，接收成员 A 的已定向记录。默认 pipeline 继续调用原来的 B 入口。

| 名称 | 清晰度映射 | 清晰度参考 / 对比度参考 | 清晰度 / 曝光 / 对比度权重 | 独立噪声项 |
| --- | --- | --- | --- | --- |
| E00 | 截断对数 | 1000 / 64 | 0.45 / 0.35 / 0.20 | 无 |
| E01 | 单调软映射 | 1000 / 64 | 0.45 / 0.35 / 0.20 | 无 |
| E03 | 截断对数 | 2049.261240 / 67.425099 | 0.50 / 0.40 / 0.10 | 无 |
| E06 普通融合 | E01 软映射 | 1000 / 64 | 0.45 / 0.35 / 0.20 | 清晰度子分内占 20%，噪声尺度 12 |
| E06 强融合 | E01 软映射 | 1000 / 64 | 0.45 / 0.35 / 0.20 | 清晰度子分内占 30%，噪声尺度 8 |

独立评估的 E03 使用已经存在的第 2 折配置。五个已拟合配置中，它的清晰度参考值位于中位数。此选择只用既有参数，未重新拟合或比较验证结果。历史 E03 的 10/20 来自五折各自模型的合计，不是第 2 折单个配置的 20 组分数。复现历史五折时按原划分给每个组使用其验证折对应的归档参数。两种 E06 均使用固定 E01 参数，评价时无需学习。

## 答辩算法流程

1. **输入与尺度。** A 读取原图、校正 EXIF 方向并生成标准化 PNG。B 继承原图 ID 和读图状态。透明区域使用灰底 127。清晰度计算用灰度图，长边超过 512 时等比例面积缩小，小图保留原尺寸；曝光和对比度用标准化原尺寸，避免缩小掩盖亮暗剪切。
2. **清晰度。** `x = Var(ΔY)`，`Δ` 为 3×3 五点核，中心 −4，上下左右各 +1。E00、E03 先截断再计算 `S = 10 × log(1+min(x,R)) / log(1+R)`。E01 与 E06 用 `S = 10 × √x / (√x + 0.25√R)`，在参考值 `R` 得 8 分并保留高端区分能力。原始 89 张成功图中 E00 有 45 张清晰度满分，E01 没有清晰度满分，整体排序效果需另看 Top‑1 和成对指标。
3. **曝光与对比度。** `E = 10 × (1 − P(Y ≤ 12) − P(Y ≥ 243))`。对比度为 `C = 10 × min(Std(Y)/R_c, 1)`。高调、低调或舞台暗背景可能天然产生较高剪切比，若和人工偏好冲突，应从逐图分数解释。
4. **噪声。** 像素独立白噪声经过五点 Laplacian 后，方差约是输入噪声方差的 20 倍，容易被误读为细节。在 512 尺度上，对每个 2×2 块算对角 Haar 系数 `d=(a−b−c+d_px)/2`。以 2×2 块均值图的 Sobel 能量作结构指标，经 5×5 平均后选最低 30% 的位置，用 `σ=median(|d−median(d)|)/0.67449` 估计噪声。用 `N=10 exp(−(σ/s)^2)` 得独立噪声分，把清晰度换为 `S'=(1−λ)S+λN`；普通版 `(λ,s)=(0.20,12)`、强版 `(0.30,8)`。融合方案没有再从 Laplacian 减去一次噪声方差。真实纹理仍可能影响噪声代理。
5. **总分与学习。** `Q=w_s S'+w_e E+w_c C`，范围 0–10，未融合版本使用 `S'=S`。此前 E03 在各训练折用 Laplacian 方差第 75 百分位、亮度标准差第 90 百分位定参考值。步长 0.05 枚举和为 1 的非负权重，以场景组平均的 logistic 成对损失拟合，附加 0.25 倍偏离原权重的平方惩罚。严格偏好以得分差监督，人工并列用对称损失，拒选作为单独的评价结果。答辩时应区分画质监督与人工的构图、表情、取景偏好。
6. **排序与评估。** 纯画质采用现有 D 排序。同组人工并列首位取其一均命中；失败样本留在分母，无法比对的成对记录不计入成对分母。B 与美学之间的 70/30 权重是 pipeline 参数，和 B 内部三项权重是两层配置。

## 强融合的排序变化

只重新读取既有场景折预测和原人工排名，未重跑学习。严格偏好按正确为 1、模型并列为 0.5、反向为 0，直接比较两种方法的得分。拒选涉及的候选对没有严格人工强弱关系，单独计数。

| 强融合相对 | 严格对改善 | 严格对退化 | 拒选相关顺序变化 | Top‑1 改善 / 退化 |
| --- | ---: | ---: | ---: | ---: |
| E00 | 12 | 6 | 2 | 3 / 0 |
| E01 | 6 | 5 | 4 | 2 / 1 |
| E03 历史折模型 | 13 | 9 | 3 | 2 / 2 |
| E04 历史折模型 | 5 | 7 | 5 | 2 / 1 |
| E06 普通融合 | 5 | 3 | 2 | 1 / 1 |

普通和强融合都是 10/20。强融合有一组由错转对、一组由对转错，逐组理由留在本地审核记录。相对普通融合，强版成对准确率由 65.00% 升至 66.43%，强噪声升分由 33/60 降至 15/60。旧的“保留了多少 E01 顺序”只能量化变化幅度，这次按人工严格偏好逐对验证意图。保留两个候选，在独立集同时比较命中、成对准确率、拒选与影像类型分布。

```powershell
$py = 'python'
$p = 'outputs/experiments/member_b_quality'
& $py -B scripts/analyze_member_b_frozen.py data/selection_v2 "$p/cv_20261215" "$p/e06_e09_delivery_20261215" "$p/frozen_order_review_new"
```

## 独立测试一键评估

在 `data/selection_v2/test/group_0021/` 等新组放照片，组编号与既有 train/dev 不重用。推荐在 `test/annotations.csv` 中保存测试专用标签，也支持根目录包含测试组的合并标签。沿用五列 `group_id,ranked_image_ids,tie_image_ids,reject_image_ids,primary_reason`，例如严格排名 `02>01>03`，并列用 `|`，文件名主干与标签 ID 一致并保留前导零。

```powershell
$py = 'python'
& $py -B scripts/evaluate_member_b_frozen.py
# 单独切换到一个冻结版本
& $py -B scripts/evaluate_member_b_frozen.py --candidate E06_strong
```

默认使用全部五项，输出写入新的本地时间戳目录。脚本检查组编号、候选与标签对齐，以及 train/dev 与 test 之间的字节、方向校正后像素、近重复哈希；有疑似泄漏时保存报告并停止。场景独立性仍需人工复核。每组只跑一次 A，所有 B 版本使用同一批标准化文件。输出含 `run_config.json`、`split_audit.json`、`comparison.csv`、各版逐图分数、逐组预测与失败。若候选独有故障使成功集合改变，先写出失败记录并停止。测试目录当前为空，已确认脚本提示后退出。没有实拍独立测试命中率。

## 完整系统联调方案

1. A/D 确认相同候选、主评策略及失败口径。A 复核 MPO 首帧、EXIF、原图 ID 和裁剪映射后固定代码提交。C 准备本地 NIMA 权重并按 C 文档校验，运行入口会调用现有 NIMA 校验与模型加载。需要复核时另行准备本地 Qwen 的运行程序及模型文件。审核时记录 A/C/D 提交、模型摘要和运行环境。
2. 第一轮固定为 70% B + 30% NIMA，关闭可选复核和裁剪，比较 E00 与所有候选。可另跑同一套 `quality_then_aesthetic`，其画质边际为 0.2。策略和阈值应在看到独立测试结果前确定。A 和 NIMA 对每组计算一次，审查脚本在进程内暂时注入缓存和每版 B 分数，调用真实 `src.pipeline.run_selection`；离开调用后恢复绑定。保留每组最终推荐、复核前推荐、失败及 E00 对照。
3. 第二轮可启用本机 Qwen 与裁剪。各版使用同一模型、复核种子、提示和候选数规则。画质变化可能使复核收到不同照片，应同时报告复核前后命中、有效复核数和回退数。裁剪建议沿用现有 A/B 裁剪评分，作为功能复核，不进入原图命中计算。
4. 用 `pipeline_vs_E00.csv` 核对纠正与退化，结合逐组报告核实 A 失败、C 失败、D 改选或复核回退。NIMA 对 A 成功候选评分出错时运行停止；有可选 Qwen 运行时错误时保存确切的回退状态。本机暂缺 NIMA 和 Qwen 资产，真实模型联调待执行。合成数据已验证真实 pipeline 的接线，C 分数使用测试替身。

```powershell
& $py -B scripts/evaluate_member_b_frozen.py --mode pipeline --strategy weighted
& $py -B scripts/evaluate_member_b_frozen.py --mode pipeline --strategy quality_then_aesthetic
& $py -B scripts/evaluate_member_b_frozen.py --mode pipeline --strategy weighted --review --suggest-crops
```

## 代码与实验日志索引

- `config/quality.py`、`src/quality.py` 提供历史评分配置与 B 的单图、批量及裁剪入口，选配软映射、主体项和独立 MPO 首帧处理。E00 历史基准与 E01–E05 见 `docs/member_B_quality_optimization.md`。
- `scripts/audit_member_b_annotations.py`、`scripts/cross_validate_member_b_quality.py`、`scripts/robustness_member_b_quality.py` 实现标注与场景检查、五折和合成退化。协议和数据口径见 `docs/member_B_quality_cross_validation.md`。
- `src/quality_features.py` 实现正式的噪声估计和融合，`scripts/member_b_experimental_features.py` 保留梯度与多尺度实验实现。`scripts/measure_member_b_advanced.py`、`scripts/evaluate_member_b_advanced.py` 实现 E06–E09 消融。脱敏结果、时延及失败原因汇总见 `docs/member_B_quality_e06_e09.md`。
- `config/member_b_frozen.json`、`src/member_b_frozen.py`、`scripts/evaluate_member_b_frozen.py`、`scripts/analyze_member_b_frozen.py` 和 `tests/test_member_b_frozen.py` 提供版本冻结、独立评价、系统对照及排序变化审核。
