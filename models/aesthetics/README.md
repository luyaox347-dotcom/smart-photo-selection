# 成员 C 模型与环境

## 整图和裁剪美学评分

**NIMA / Inception-ResNet-v2 / AVA** 使用 IQA-PyTorch 发布的完整摄影审美权重。论文用十档评价分布表示人对照片的打分，并用地球移动距离训练。项目直接使用冻结权重进行推理。网络输出十个概率，先计算人均评分的期望值，再用 `10 × (期望值 − 1) / 9` 转成 0–10 分。 [Talebi 和 Milanfar，TIP 2018](https://arxiv.org/abs/1709.05424) · [IQA-PyTorch 的实现](https://iqa-pytorch.readthedocs.io/en/latest/_modules/pyiqa/archs/nima_arch.html)

| 项目 | 实测值或版本 |
| --- | --- |
| `models/aesthetics/NIMA_InceptionV2_ava-b0c77c00.pth` | 218,027,161 字节 |
| 权重发布修订 | `f480f1d8f73dfa374670097cb4098d4a13704165` |
| SHA-256 | `b0c77c00c789565be8e6af96c1641bbad716c1592bff1cdc749c6006b95bd34e` |
| 推理参数量 | 54,321,834 |
| 输入 | A 的标准化副本。RGB、透明区域垫灰色 127、短边缩放至 299、中心裁剪 299×299、通道均值和标准差均为 0.5 |

从固定修订下载后放在表中位置，可用 `SMARTPHOTO_NIMA_WEIGHTS` 指向同一文件的其他位置。加载时会核验大小与 SHA-256。完整 checkpoint 已覆盖骨干网络，构建时关闭额外的骨干权重下载。 [固定权重下载](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/f480f1d8f73dfa374670097cb4098d4a13704165/NIMA_InceptionV2_ava-b0c77c00.pth) · [权重发布清单](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/tree/f480f1d8f73dfa374670097cb4098d4a13704165)

Windows 离线包内含 Python 及已校验的模型。源码安装请按[跨电脑运行与集成](../../docs/member_C_integration.md)执行。

## 本机候选复核

复核使用 Qwen 官方 **Qwen3-VL-2B-Instruct-GGUF**，语言权重采用 Q4_K_M，视觉编码器采用 FP16。实测用 llama.cpp b12774 的 Windows x64 CPU 版，8 线程，4096 上下文，图片最长边 512 像素。两份权重合计 1,926,804,800 字节。 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) · [llama.cpp b12774](https://github.com/ggml-org/llama.cpp/releases/tag/b12774)

| 放置位置 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `models/vlm/Qwen3VL-2B-Instruct-Q4_K_M.gguf` | 1,107,409,952 | `089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae` |
| `models/vlm/mmproj-Qwen3VL-2B-Instruct-F16.gguf` | 819,394,848 | `c3d5afbef5287953acd57b4043d2269456e5761a4eaccb3b71b062996970aea5` |
| `llama-b12774-bin-win-cpu-x64.zip` | 25,288,075 | `44b70b20f3374eec3d16a002beceefef33cc3565678caeb3eea5f6cacba61836` |

下载两份模型到 `models/vlm/`，运行包解压到 `.run/llama/` 并保留同目录的 DLL。需要使用其他位置时，分别设置 `SMARTPHOTO_VLM_MODEL_DIR` 和 `SMARTPHOTO_LLAMA_SERVER`。 [固定修订的语言权重](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/Qwen3VL-2B-Instruct-Q4_K_M.gguf) · [固定修订的视觉权重](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/mmproj-Qwen3VL-2B-Instruct-F16.gguf) · [Windows CPU 运行包](https://github.com/ggml-org/llama.cpp/releases/download/b12774/llama-b12774-bin-win-cpu-x64.zip)

使用 `Get-FileHash -Algorithm SHA256 -LiteralPath '<文件路径>'` 核对下载文件。程序在复核时启动一个仅监听本机的进程，退出会话时关闭。用 `python scripts/run_c_experiment.py sample --review` 验证模型加载、两图和三图复核。
