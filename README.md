# 🚀 从零造一个大语言模型：CS336 动手教程

> 这是一套**完全面向 ML 零基础开发者**的手把手教程：跟着 Stanford CS336（Language Modeling from Scratch）的五个大作业，从「张量是什么」开始，亲手造出 BPE 分词器、Transformer、FlashAttention、分布式训练、Scaling Laws、数据处理流水线，直到用 GRPO 微调出一个会做题的小模型。
>
> **主线**：不写一行"调包"代码——Linear、Attention、AdamW、FlashAttention、DDP、GRPO 全部自己实现，测试驱动，每一步都有测试告诉你"对了"。
>
> **适合谁：** Python 会一点（不熟也没关系，代码里都会讲）、PyTorch 完全没用过、数学只剩 matrix-intuition 水平的线性代数直觉（微积分/概率全忘了——用到的时候我们现场补）。
>
> **前置：** 建议先学完 [matrix-intuition](../matrix-intuition)（向量/矩阵/注意力直觉）。没学完也能跟上，相关概念会简要回顾。
>
> **承诺：** 每个概念都从 0 讲透，每一行代码、每一条命令都写清楚；所有测试在 GPU 服务器上远程跑通（Mac 本地写代码，一键同步）。

---

## 🤔 这门课和"直接啃 CS336"有什么区别？

CS336 官方作业假设你会 PyTorch、懂 Transformer、有 GPU 编程经验。这门课把这些假设全部拆掉：

- 没用过 PyTorch？→ Week 1-2 从 tensor 和 autograd 教起，用 matrix-intuition 的 numpy 神经网络做过渡
- 看不懂 attention 公式？→ matrix-intuition 的玩具版 Attention/RoPE 在这里升级成工业版（Week 5-7）
- 没碰过 CUDA？→ Week 10-11 从"为什么 GPU 适合矩阵乘"和 Triton 启蒙讲起，再实现 FlashAttention（Week 12）
- 没学过强化学习？→ Week 17 用四能手算的小函数讲透策略梯度、KL 散度、clip，Week 18 再上 GRPO
- 所有实验**小规模复现**（TinyStories 子集 + 迷你模型），单卡 A800 几分钟跑完

---

## 📖 怎么用这套教程

```
stanford-cs336-study/（仓库根）
├── learning-guide/   ← 教程正文（按周阅读，mdbook 构建）
├── llmlab/           ← 你的战场：函数体是空的（raise NotImplementedError("TODO")），测试已经写好
├── reference/        ← 参考答案：完整实现，测试全绿
├── tests/            ← 132 个测试，按周编号（test_w01_* … test_w18_*）
├── figures/          ← 所有配图的生图脚本 + 生成好的 PNG（想改图就改脚本重跑）
└── scripts/          ← 同步脚本、训练脚本、端到端冒烟测试
```

1. **按顺序读，别跳。** 每周都依赖前面。
2. **边读边动手。** 看到"请这样写代码"，就真的去 `llmlab/` 里写。
3. **每写完一块就同步到 GPU 跑测试。** 绿了再往下走。
4. **卡住超过 20 分钟，去看参考答案**（`reference/` 里的同名文件），看懂后**自己重写一遍**。

> 🖼️ 关于图片：所有涉及精确坐标、架构、流程的图都是**脚本生成的 PNG**（在 `figures/` 里），教程直接引用图片，不用会变形的 ASCII 图。想调整任何一张图，改 `figures/gen_*.py` 脚本重新运行即可。

---

## 💻 工作流：Mac 写代码，GPU 跑测试

本课程的代码需要 CUDA GPU（Triton、FlashAttention、真实训练），所以：

```bash
# 1. 在 Mac 上编辑 llmlab/ 里的代码（用你顺手的编辑器）

# 2. 一键同步到 GPU 服务器（ssh 别名 gpu）
make sync          # = bash scripts/sync_to_gpu.sh

# 3. 在 GPU 服务器上跑测试
make gpu-test K=w01        # 跑第 1 周（你的实现）
make gpu-check K=w01       # 跑第 1 周参考答案（应该全绿）

# 也可以直接：
bash scripts/gpu_pytest.sh "w05 or w06" reference
```

> 首次使用：先 `bash scripts/download_data.sh` 下载 TinyStories 数据到服务器（Week 9 大作业用）。

---

## 📚 课程地图（18 周）

| 周 | 主题 | 你会实现 | 对应 CS336 |
|---|---|---|---|
| [Week 1](./learning-guide/week01/README.md) | PyTorch 启蒙 | 张量运算、广播、自动求导 | 前置 |
| [Week 2](./learning-guide/week02/README.md) | 第一个神经网络 | TwoLayerNet、训练循环、XOR | 前置 |
| [Week 3](./learning-guide/week03/README.md) | 文本变数字 | UTF-8、玩具版 BPE | A1 |
| [Week 4](./learning-guide/week04/README.md) | BPE 分词器 | 高效训练、encode/decode | A1 |
| [Week 5](./learning-guide/week05/README.md) | Transformer 部件（上） | Linear、Embedding、RMSNorm、SwiGLU | A1 |
| [Week 6](./learning-guide/week06/README.md) | Transformer 部件（下） | softmax、SDPA、因果掩码、RoPE | A1 |
| [Week 7](./learning-guide/week07/README.md) | 组装 Transformer | MHA、Block、完整 LM、数参数 | A1 |
| [Week 8](./learning-guide/week08/README.md) | 训练 | 交叉熵、AdamW、lr 曲线、裁剪、存档 | A1 |
| [Week 9](./learning-guide/week09/README.md) | 生成与评估 | 温度/top-p 采样、困惑度、讲故事 | A1 |
| [Week 10](./learning-guide/week10/README.md) | GPU 思维 | 算账、profiler、混合精度 | A2 |
| [Week 11](./learning-guide/week11/README.md) | Triton 入门 | vector add、fused softmax kernel | A2 |
| [Week 12](./learning-guide/week12/README.md) | FlashAttention | 在线 softmax、Triton Flash | A2 |
| [Week 13](./learning-guide/week13/README.md) | 分布式训练 | all-reduce、mini-DDP | A2 |
| [Week 14](./learning-guide/week14/README.md) | Scaling Laws | 幂律拟合、IsoFLOP 分析 | A3 |
| [Week 15](./learning-guide/week15/README.md) | 数据处理 | 抽取、过滤、MinHash+LSH 去重、去污染 | A4 |
| [Week 16](./learning-guide/week16/README.md) | SFT | loss mask、指令微调 | A5 |
| [Week 17](./learning-guide/week17/README.md) | RL 启蒙 | 折扣回报、策略梯度、KL、clip | A5 |
| [Week 18](./learning-guide/week18/README.md) | GRPO 实战 | 组内优势、裁剪目标、GRPO 训练 | A5 |

---

## ✅ 学完你会得到什么

- 一个**你自己从零写的** LLM 工具箱：BPE 分词器、完整 Transformer LM、AdamW、FlashAttention（Triton）、mini-DDP、MinHash 去重、SFT 流水线、GRPO 训练器。
- 对 LLM 全栈的直觉：数据 → 分词 → 架构 → 训练 → 推理 → 系统优化 → 规模法则 → 对齐，每一环都亲手做过。
- 读真实代码库（nanoGPT、vLLM、TRL）不再发怵的能力。

---

## 🧭 常用命令速查

```bash
make sync                       # 同步代码到 GPU 服务器
make gpu-test K=w07             # 第 7 周测试（你的实现）
make gpu-check                  # 全部测试跑参考答案（应全绿）
python3 figures/gen_all.py      # 重新生成所有配图（Mac 本地）
mdbook build                    # 构建教程网页版
python3 figures/gen_all.py && mdbook serve   # 本地预览教程
```

> 卡住时，参考答案在 `reference/` 里和你编辑的文件**同名**的那个文件。

---

准备好了吗？从 **[Week 1：PyTorch 启蒙](./learning-guide/week01/README.md)** 开始你的旅程吧！
