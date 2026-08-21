# 第 3 章：完整 LM——从 token 到 logits

> 本章你将：
> - 精读全书重点图 `w07d1_architecture.png`：从 token ids 到 logits 的完整流水线，每个方框都是你写的代码；
> - 认识 `nn.ModuleList`——"PyTorch 认账的列表"，叠 N 层就靠它；
> - 说清 **logits 是什么**：词表里每个候选 token 的"打分"，还不是概率；
> - 组装 `TransformerLM`，把本周 7 个测试全部跑绿——包括整模型层面的因果性验证 `test_lm_is_causal`。

---

## 3.1 先看全景：全图精读

![TransformerLM 架构：从 token ids 到 logits](../../figures/out/w07d1_architecture.png)

从上到下，把这张图读成一句话：

**一串 token 编号进去，查表变成向量，被 N 个一模一样的 TransformerBlock 接力加工，最后归一化、过一个线性层，每个位置吐出对整个词表的打分。**

逐方框对号入座（括号里是张量形状，`B` = 批量、`T` = 序列长度）：

| 方框 | 来自 | 干什么 | 形状 |
|---|---|---|---|
| token ids | Week 3-4 的分词器 | 文本切成的整数编号 | $(B, T)$ |
| Embedding | Week 5 第 2 章 | 查表：编号 → 坐标向量 | $(B, T, d_{\text{model}})$ |
| TransformerBlock × N | 第 2 章 | 每块：RMSNorm → 多头注意力 → +残差 → RMSNorm → SwiGLU → +残差 | 形状不变 |
| 最终 RMSNorm | Week 5 第 3 章 | 出口前再统一一次尺子 | 形状不变 |
| LM head（线性层） | Week 5 第 1 章 | $d_{\text{model}}$ 维向量 → 词表大小的打分 | $(B, T, \text{vocab})$ |
| logits | 本章 3.2 节 | 每个位置、每个候选 token 的分数 | $(B, T, \text{vocab})$ |

注意图里两条**灰色的绕行箭头**（标注"残差"）：它们绕过注意力和 FFN，把输入直接送到加法点——就是第 2 章的梯度高速公路在图上的样子。还有两点值得盯一眼：

1. **块内部形状始终不变**：$(B, T, d_{\text{model}})$ 进去、原样出来——这就是积木能无限堆叠的原因（第 1 章的 `test_mha_shape` 在模块层面守的就是这件事）。
2. **全图只有一头一尾改变维度**：Embedding 把"编号"升维成 $d_{\text{model}}$，LM head 把 $d_{\text{model}}$ 映射到词表大小。中间所有计算都发生在 $d_{\text{model}}$ 维的"思考空间"里。

---

## 3.2 logits 是什么：每个候选 token 的打分

LM head 的输出叫 **logits**（读音 /ˈloʊdʒɪts/，复数），形状 $(B, T, \text{vocab})$——**每个位置**对应词表里**每个候选 token** 的一个分数。

它不是概率！三个关键区别：

| | logits | 概率 |
|---|---|---|
| 取值范围 | 任意实数（可正可负可大于 1） | $[0, 1]$ |
| 总和 | 任意 | 恒为 1 |
| 怎么变成概率 | 过一遍 softmax（Week 6 第 1 章） | —— |

直觉：**logits 是"阅卷老师打的原始分"，softmax 是"换算成排名百分比"**。比如位置 $t$ 的 logits 是 `[2.1, -0.5, 3.7, ...]`（长度 = 词表大小），意思是"模型觉得下一个 token 是第 0 号的倾向打 2.1 分、是第 2 号的倾向打 3.7 分"——分数越大越看好。训练时（Week 8）拿它和正确答案是第几号去算交叉熵损失；生成时（Week 9）对它做 softmax 再采样。本周只管把它算出来。

为什么每个位置都有一组打分？因为语言模型的本质是：**每个位置都根据"截至目前的序列"预测下一个 token**。输入 `["小", "猫", "追"]`，模型同时输出三组 logits：位置 0 那组预测"小"后面该接什么（期望"猫"得分高），位置 1 那组预测"小猫"后面接什么，位置 2 那组预测"小猫追"后面接什么——**一次前向，T 道完形填空**。这就是 Week 8 训练效率的来源。

> 📌 **AI 联系：** 你和 ChatGPT 对话时，它每蹦出一个字，背后就是一次这样的前向：把已有对话编成 token ids，算出最后一个位置的 logits，softmax 采样一个 token 接上去，再来一遍。Week 9 你会亲手写出这个循环。

---

## 3.3 组装：参考答案逐行讲

打开 `llmlab/transformer.py` 的 `TransformerLM`，对照参考答案（`reference/transformer.py`）：

```python
def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int,
             d_ff: int, rope_theta: float = 10000.0, max_seq_len: int = 256):
    super().__init__()
    self.vocab_size = vocab_size
    self.d_model = d_model
    self.token_embedding = Embedding(vocab_size, d_model)
    # 所有块共享同一份 RoPE 角度表（cos/sin 是固定的，不是参数）
    rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, max_seq_len)
    self.blocks = nn.ModuleList(
        TransformerBlock(d_model, num_heads, d_ff, rope) for _ in range(num_layers)
    )
    self.ln_final = RMSNorm(d_model)
    self.lm_head = Linear(d_model, vocab_size)
```

逐行讲：

1. **六个配置参数**：词表大小、模型维度、层数、头数、FFN 隐藏维度，外加 RoPE 的两个超参（基准频率 `rope_theta` 和最大序列长度 `max_seq_len`，都有默认值）。这六个数就是"一个模型的规格书"——Llama 和 GPT 的区别，在结构层面就只是这行参数表的区别。
2. **`self.token_embedding = Embedding(vocab_size, d_model)`**：Week 5 你写的查表层，`weight` 是 $(\text{vocab}, d_{\text{model}})$ 的大表。
3. **共享 RoPE**：只造**一个** `RotaryPositionalEmbedding` 对象，传给所有块。注意它的维度是 `d_model // num_heads`——RoPE 作用在每个头内部的 $d_k$ 维上（第 1 章切头之后才涂），不是 $d_{\text{model}}$。为什么能共享？因为 cos/sin 表是固定的角度表（Week 6 讲过，它是 buffer 不是参数），所有块查的是同一张表，没必要各存一份。
4. **`nn.ModuleList(...)`**：本节唯一的 API 新面孔，详见 3.4 节。
5. **`self.ln_final = RMSNorm(d_model)`**：图上的"最终 RMSNorm"——N 个块出来后、进 LM head 之前，再统一一次尺子。
6. **`self.lm_head = Linear(d_model, vocab_size)`**：从"思考空间"到"词表打分"的最后一跃。

forward 短得令人感动：

```python
def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
    x = self.token_embedding(token_ids)
    for block in self.blocks:
        x = block(x)
    return self.lm_head(self.ln_final(x))
```

四行 = 全图：查表 → 逐块加工（`for` 循环把每个块的输出喂给下一个）→ 最终归一化 → LM head 出 logits。

---

## 3.4 `nn.ModuleList`：PyTorch 认账的列表

叠 N 层，第一反应是用 Python 普通列表：

```python
self.blocks = [TransformerBlock(...) for _ in range(num_layers)]  # ❌ 坑！
self.blocks = nn.ModuleList(TransformerBlock(...) for _ in range(num_layers))  # ✅
```

（`for _ in range(num_layers)` 是生成器表达式——"把括号里的东西重复造 num_layers 个"，下划线 `_` 表示层号用不到。）

两者看着只差一个包装，区别是生死性的：**`nn.Module` 只会登记"认识的"子模块**。你把子模块塞进普通 Python 列表，PyTorch 的登记系统（`model.parameters()`、`model.to("cuda")`）**看不见它们**——后果是：这些块的参数不会出现在参数表里（优化器管不到它们，永远不会被训练！），模型搬 GPU 时它们还留在 CPU。而 `nn.ModuleList` 是一个"PyTorch 认账的列表"：用法和普通列表一样（能 `for` 遍历、能按下标取），但里面的每个模块都会被正常登记。

> ⚠️ **易踩坑：** 用了普通列表的模型**能前向跑、不报错**，只是"块的参数永远停在初始随机值"——训练时 loss 怎么都降不下去，而且极难排查。这是 PyTorch 新手最贵的坑之一。本周的 `test_num_parameters`（第 4 章讲）能抓住它：参数没登记，总数就对不上。

---

## 3.5 测试讲读：整模型层面"不偷看未来"

三个新测试，先看形状（`test_lm_logits_shape`）：

```python
def _tiny_lm(tf, vocab=32, d=16, layers=2, heads=4, d_ff=48):
    return tf.TransformerLM(vocab_size=vocab, d_model=d, num_layers=layers,
                            num_heads=heads, d_ff=d_ff, max_seq_len=16)

def test_lm_logits_shape(mod):
    lm = _tiny_lm(tf)
    ids = torch.randint(0, 32, (2, 7))
    logits = lm(ids)
    assert logits.shape == (2, 7, 32)
```

玩具模型：词表 32、d_model 16、2 层、4 头、d_ff 48（记住这组数，第 4 章要数它的参数）。输入 `(2, 7)` 的随机 token 编号（`torch.randint(0, 32, (2, 7))` = 造 0 到 31 的随机整数张量），输出必须是 `(2, 7, 32)`——批量 2、序列 7、**每个位置 32 个候选打分**。

重头戏是 `test_lm_is_causal`——第 1 章在**单个注意力模块**上验证过的因果性，现在上升到**整个模型**：

```python
def test_lm_is_causal(mod):
    torch.manual_seed(0)
    lm = _tiny_lm(tf)
    ids = torch.randint(0, 32, (1, 8))
    logits1 = lm(ids)
    ids2 = ids.clone()
    ids2[0, 7] = (ids2[0, 7] + 1) % 32
    logits2 = lm(ids2)
    assert torch.allclose(logits1[0, :7], logits2[0, :7], atol=1e-5)
```

逻辑和第 1 章一脉相承：把**最后一个 token 换掉**（`(ids2[0, 7] + 1) % 32` 保证换成一个不同的编号，`% 32` 是取余防越界），重跑一遍，断言**前 7 个位置的 logits 完全不变**。

为什么值得在整模型层面再测一次？因为因果性是个**涌现性质**——单个模块对了，组装起来未必对：

- Embedding 是把每个位置独立查表，天然因果 ✓；
- 每个注意力头有因果掩码 ✓（第 1 章守住了）；
- SwiGLU 和 RMSNorm 逐位置操作，不跨位置交流 ✓；
- 但只要你**任何一处**手滑（比如掩码忘了传、 transpose 错了维度把序列维搅乱），未来信息就会顺着某个管道泄漏到前面的位置。

8 个 token 经过 2 层 × 4 头的加工，任何一个位置偷看了位置 7，断言立刻变红。这个测试是你整条流水线的"防伪标签"：**语言模型的立身之本——只用过去预测未来——被钉死在测试里。**

最后瞄一眼 `test_lm_forward_deterministic`：同样的种子建两个模型、喂同样的输入，输出必须逐位相等。它守护的是"初始化可复现"——科研和调试的刚需：别人的实验你要能复现，就得能造出**一模一样**的初始权重。

> 💡 **你可能会问：模型还没训练，这些 logits 有意义吗？**
>
> 没有——现在它是"随机打分机"：权重全是随机初始化，logits 接近均匀乱猜。这完全正常！本周的里程碑是**结构正确**（形状对、因果对、参数对），Week 8 喂数据训练之后，这些分数才会长出让"猫"跟在"小"后面的智慧。

> 📌 **划重点：** TransformerLM = Embedding 查表 → `nn.ModuleList` 串起 N 个共享同一份 RoPE 的 TransformerBlock → 最终 RMSNorm → LM head 出 logits。logits 是每个位置对整个词表的原始打分（不是概率，softmax 才是）。"改动最后一个 token，前 T-1 个位置的 logits 分毫不动"——因果性从单模块到整模型，全部有测试背书。

---

## 动手练习

1. 实现 `llmlab/transformer.py` 里 `TransformerLM` 的 `__init__` 和 `forward`，sync 后跑 `bash scripts/gpu_pytest.sh w07`——除了 `test_num_parameters`（第 4 章的事），其余应该全绿。
2. 思考题：为什么 `test_lm_is_causal` 断言的是 `logits1[0, :7]` 而不是全部 8 个位置？位置 7 的 logits 该不该变？
3. 纸笔题：玩具配置（vocab 32、d_model 16、2 层、4 头、d_ff 48、max_seq_len 16）下，cos/sin 角度表的形状各是多少？它们算可训练参数吗？

## 参考答案

第 1 题实现见 `reference/transformer.py` 的 `TransformerLM`（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：位置 7 的 logits **应该变**——它的输入里"截至位置 7 的序列"包含了被换掉的新 token，预测当然跟着变。前 7 个位置（下标 0-6）看不到位置 7，才必须纹丝不动。切片 `[0, :7]` 恰好把"必须不变的"和"理应变化的"分开，少切一个多切一个都不对。

第 3 题：$d_k = 16 / 4 = 4$，频率对数 $d_k / 2 = 2$，所以 cos 表和 sin 表都是 $(16, 2)$（max_seq_len × d_k/2）。**不算**可训练参数——它们是按公式预计算的固定角度表，注册为 buffer，`requires_grad` 为 False，也不进 `model.parameters()`。第 4 章数参数时会再遇到这个区别。

---

模型活了——一串编号进去，$(B, T, \text{vocab})$ 的打分出来。交付前最后一道工序：**数数这台机器有多少零件**，顺便学会徒手估算任何规模模型的参数量。

👉 **[第 4 章：数数参数](./04-数数参数.md)**
