# SmartPhotoSelection

智能选片课程项目：对同一场景的一组照片进行预处理、画质和美学评分，综合排序并给出推荐。Streamlit 界面入口为 `app.py`。

## 环境与启动

建议使用 Python 3.10.x。创建虚拟环境并安装 `requirements.txt` 中的依赖。NIMA 权重的来源、校验值和放置位置见 [`models/aesthetics/README.md`](models/aesthetics/README.md)。可选的本地 Qwen 复核环境见 [`docs/member_C_integration.md`](docs/member_C_integration.md)。

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## 测试集 A

测试集 A 放在 `data/testA/`，按组目录组织；数字命名图片和 `GT.jpg` 都作为候选输入，选中 `GT` 记为命中。默认使用纯画质排序；所有图片仍记录美学分供分析。运行评估：

```bash
python scripts/evaluate_test_a.py
```

逐组预测和汇总分别写入 `outputs/experiments/testA/testa_comparison.csv` 与 `summary.json`。默认策略为 `quality`。使用 `--strategy quality_then_aesthetic --quality-margin 0.2` 时，距最高画质分不超过 0.2 分的候选按美学降序排列，其余按画质排列；候选美学缺失时保留画质排序。0.2 是待开发集校准的初始阈值。`--strategy weighted` 保留 `0.7 × quality_score + 0.3 × aesthetic_score` 对照。多模态复核关闭，每组完整评分保存到 `scores.json`。比较策略时使用不同的 `--output-dir`。测试集数据和评估输出不应提交到 Git。

## 模块

- `src/preprocessing.py`、`src/cropping.py`：图像预处理与候选裁剪（A）
- `src/quality.py`：传统画质评分（B）
- `src/aesthetics.py`、`src/multimodal.py`：NIMA 美学评分与可选 Qwen 复核（C）
- `src/ranking.py`、`src/pipeline.py`、`app.py`：综合排序、系统流程与界面（D）

交接和实验说明见 `docs/` 与 `outputs/experiments/`。
