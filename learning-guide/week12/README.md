# 本周导读：Week 12 —— FlashAttention：注意力也可以省内存

> **本周定位：** CS336 **A2 系统篇（Week 10–13）** 的第三周，也是全课程**最难的一周**。Week 10 你学会了给训练算账（roofline：访存比计算贵），Week 11 你学会了写 Triton kernel——本周把这两门手艺合体，攻克现代大模型最重要的一个 kernel：**FlashAttention**。它不改动注意力的数学结果一分一毫，却让显存从 $O(N^2)$ 降到 $O(N)$，速度还快好几倍。今天所有能处理长上下文的模型，底层都跑着它。
>
> **适合谁：** 已完成 Week 6（注意力）、Week 10（roofline）、Week 11（两个 Triton kernel）的人。本周数学比前面任何一周都密，我们会把在线 softmax 的推导**一步不跳**地走完，你只需要跟上，不需要任何预习。
>
> **承诺：** 本周结束时，你能说清朴素注意力的显存为什么会炸（$N^2$ 分数矩阵落 HBM），能独立推出在线 softmax 的 rescale 公式（$\alpha = e^{m_{\text{old}} - m_{\text{new}}}$），能手写 PyTorch 分块版 Flash，能把同一个算法翻译成 Triton kernel——并且亲自踩过（或避开）`input_precision="ieee"` 这个 TF32 的坑。

---

## 本周要解决的一个问题

**注意力的数学很简单，为什么全世界的 GPU 都在为一个 kernel 拼命？**

因为朴素实现要构造一个 $N \times N$ 的分数矩阵：序列长度 32k 时，这一个矩阵就是 4 GB（fp32）——还只是一个样本、一个头、一层。更要命的是，它要在 HBM 和 SRAM 之间来回搬运好几趟，而 Week 10 的 roofline 告诉我们：**搬数据比算数据贵**。FlashAttention 的回答是：**这个矩阵根本不落地**——分块算、边算边归一化、算完就扔。

## 一张图看懂本周

![FlashAttention：按块扫描分数矩阵（因果 mask）](../../figures/out/w12d1_flash_tiling.png)

本周的"心法图"：把 $N \times N$ 的分数矩阵切成小方块，按 Q 块逐行、行内从左到右扫 K 块（数字 = 扫描顺序）。每扫一块，就用**在线 softmax** 更新一次"运行最大值 $m$、运行分母 $l$、未归一化输出 $O$"，扫完一整行，$O / l$ 就是这一行注意力的答案——完整的分数矩阵从头到尾没有存在过。因果 mask 的上三角（斜线块）连算都不用算，直接跳过，白省一半计算。

## 目录

| 章节 | 一句话内容 |
|---|---|
| [第 1 章：朴素注意力的瓶颈](./01-朴素注意力的瓶颈.md) | $N^2$ 分数矩阵有多大（32k → 4 GB）；为什么要落 HBM；roofline 复习：访存比计算贵 |
| [第 2 章：在线 softmax](./02-在线softmax.md) | 边扫描边维护 $m$ / $l$ / $O$；rescale 公式一步不跳的推导；现场补 logsumexp |
| [第 3 章：PyTorch 分块版 Flash](./03-PyTorch分块版Flash.md) | `flash_attention_torch` 逐段带写；因果 mask 的分块处理；与朴素版对拍 |
| [第 4 章：Triton 版 FlashAttention](./04-Triton版FlashAttention.md) | `_flash_fwd_kernel` 逐块讲；一个 program 管一个 query 块；TF32 的坑；本周测试全绿 |

## 学完你会得到什么

- **一个深入骨髓的认知**：算法的快慢不只由 FLOPs 决定，"数据在哪、搬了几趟"往往才是主角——这是系统篇（W10–W13）的灵魂。
- **一个能默写的推导**：在线 softmax 的 rescale 公式。面试、读论文、读 vLLM / FlashAttention 源码，到处都会遇到它。
- **两个你亲手写的实现**：`flash_attention_torch`（看得懂算法）和 `flash_attention_triton`（真省显存），全部与朴素注意力对拍到 $10^{-4}$ 以内。
- **一张工业界的入场券**：FlashAttention 是 Tri Dao 2022 年提出的 kernel，如今 PyTorch 的 `scaled_dot_product_attention`、vLLM、几乎所有训练框架的默认注意力路径都是它。你本周写的就是它的核心思想（简化版）。

## 常用命令速查

```bash
make sync                       # 把 Mac 上的代码同步到 GPU 服务器
bash scripts/gpu_pytest.sh w12              # 在 GPU 上跑本周测试（你的实现）
bash scripts/gpu_pytest.sh w12 reference    # 在 GPU 上跑本周测试（参考答案，应全绿）
```

> 💡 **你可能会问：为什么本周测试必须上 GPU 跑？**
>
> 本周战场 `llmlab/flash_attention.py` 顶层就 `import triton`，而 Mac 上没有 triton——测试文件开头有 `pytest.importorskip("triton")`，在 Mac 上整周会被静默跳过，给你一种"全过"的假象。所以一定要 sync 到 GPU 服务器上跑，Triton kernel 的测试也只在有 CUDA 时才执行。

> ⚠️ **易踩坑：本周是全课程最难的一周，别指望一遍过。** 第 2 章的推导值得你拿纸笔跟着算一遍；第 3 章写代码时对着推导一行行翻译；第 4 章卡住时先回看 Week 11 的两个 kernel。每周 10+ 小时的预算，本周建议给到上限。

准备好了吗？先算账——看看朴素注意力到底慢在哪、爆在哪：**[第 1 章：朴素注意力的瓶颈](./01-朴素注意力的瓶颈.md)**。
