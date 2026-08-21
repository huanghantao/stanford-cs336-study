# 本周导读：Week 7 —— 组装 Transformer：你的第一个 GPT

> **本周定位：** Week 5 你造了 Linear、Embedding、RMSNorm、SwiGLU，Week 6 你造了 softmax、缩放点积注意力、RoPE——六个零件躺在工作台上，各自测绿。本周一颗新零件都不造，只做一件事：**组装**。把它们拼成多头注意力、TransformerBlock、完整的 TransformerLM——到本周结束，你手里就是一个结构上和 GPT、Llama 同构的语言模型。
>
> **适合谁：** `llmlab/modules.py` 和 `llmlab/attention.py` 全部测试通过的人。本周的代码几乎全是"调用你已经写好的类"，真正的挑战在**张量形状的变换**和**残差连接的直觉**。
>
> **承诺：** 本周结束时，`llmlab/transformer.py` 里的 MultiHeadSelfAttention、TransformerBlock、TransformerLM、num_parameters 全部由你亲手组装完成，7 个测试在 GPU 服务器上全绿。你的模型已经"能前向跑起来"——下周（Week 8）就教它学习。

---

## 本周要解决的三个问题

1. **并行问题：** 一个注意力头只能按一种"相似度标准"看人，怎么让多个头各看各的模式、再汇合？（第 1 章）
2. **深度问题：** 层叠多了梯度会消失、训练会崩，残差连接和 pre-norm 这两根"拐杖"凭什么让几十层网络训得动？（第 2 章）
3. **账本问题：** token 进去、logits 出来的完整流水线长什么样？一个模型有多少参数，能不能不用代码、用手算出来？（第 3、4 章）

## 一张图看懂本周

![TransformerLM 架构：从 token ids 到 logits](../../figures/out/w07d1_architecture.png)

这是**全书的重点图**：token ids 查表变成向量 → 经过 N 个一模一样的 TransformerBlock（每块内部：RMSNorm → 多头注意力 → 加残差 → RMSNorm → SwiGLU → 加残差）→ 最终 RMSNorm → LM head 线性层 → 每个位置的 logits。第 1-3 章会把这张图从里到外逐块变成你的代码，第 4 章给这张图"称重"——数清每个方框里有多少参数。

## 目录

| 章节 | 一句话内容 |
|---|---|
| [第 1 章：多头注意力](./01-多头注意力.md) | 为什么要多头；(B,T,d_model)→(B,H,T,d_k) 形状之旅逐步追踪；RoPE 只加 q/k |
| [第 2 章：TransformerBlock——残差与 pre-norm](./02-TransformerBlock-残差与prenorm.md) | 残差 = 梯度高速公路；pre-norm vs post-norm；"全零输出投影时块 = 恒等"测试讲读 |
| [第 3 章：完整 LM——从 token 到 logits](./03-完整LM-从token到logits.md) | 架构全图精读；nn.ModuleList；logits = 每个候选 token 的打分；因果性整模型验证 |
| [第 4 章：数数参数](./04-数数参数.md) | num_parameters 实现；手算公式对照表；d_model/层数/词表的影响；7B 模型的组成 |

## 学完你会得到什么

- 一个**结构完整的 GPT**：从 token 编号张量进去，到 $(B, T, \text{vocab})$ 的 logits 张量出来，每一行代码都是你写的。
- 对"多头注意力形状变换"的肌肉记忆：`view` / `transpose(1, 2)` / `reshape` 这套组合拳，以后读任何 Transformer 源码都会反复见到。
- 对残差连接的**工程级直觉**：为什么它是深度网络的"梯度高速公路"，为什么输出投影为零的块严格等于恒等映射。
- 一本"参数账本"：给你任何配置（vocab、d_model、层数、d_ff），能手算出参数量——并看懂 7B 模型的参数都花在哪了。

## 常用命令速查

```bash
# Mac 上写完 llmlab/transformer.py 后：
make sync                        # 同步代码到 GPU 服务器
bash scripts/gpu_pytest.sh w07   # 在 GPU 上跑本周 7 个测试（你的实现）

# 想看参考答案的终点长什么样：
bash scripts/gpu_pytest.sh w07 reference
```

> 💡 **你可能会问：本周只是"拼装"，会不会太简单？**
>
> 恰恰相反——组装是工程里最容易翻车的环节。每个零件单测都绿，拼起来形状对不上、掩码忘了加、RoPE 涂错对象，都是家常便饭。本周的测试就是专门抓这些"组装病"的：形状测试、因果性测试、恒等性测试、参数计数测试，一张都不少。

准备好了吗？从 **[第 1 章：多头注意力](./01-多头注意力.md)** 开始。
