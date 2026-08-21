# 第 3 章：动手实战——SFT 小模型

> 本章你将：
> - 实现本周最后一个函数 `masked_cross_entropy`：右移一位对齐、`clamp_min` 双保险，全部讲透；
> - 逐段走读 `scripts/sft_example.py`——一个已在 GPU 上真跑验证的迷你 SFT 实验（加法问答）；
> - 亲眼看到数字：SFT 前回答损失 **5.82** → SFT 后 **0.0085**，模型真的学会了"问 3+5 就答 8"；
> - 跑 `bash scripts/gpu_pytest.sh w16`，本周 4 个测试全绿。

---

## 3.1 最后一块拼图：`masked_cross_entropy`

Week 8 的 `cross_entropy` 对**每个位置**都考核；本周要它"看见 `-100` 就跳过"。看参考答案（`reference/sft.py`），然后逐行拆：

```python
def masked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """只对 labels != -100 的位置算交叉熵（先做 LM 的"右移一位"对齐）。"""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    B, T, V = shift_logits.shape
    # 数值稳定的交叉熵（同 Week 8）
    shifted = shift_logits - shift_logits.max(dim=-1, keepdim=True).values
    log_probs = shifted - shifted.exp().sum(dim=-1).log().unsqueeze(-1)
    picked = log_probs.gather(-1, shift_labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    mask = shift_labels != -100
    # clamp_min(1)：整批都被 mask 掉时返回 0 而不是 nan
    return -(picked * mask).sum() / mask.sum().clamp_min(1)
```

函数分三段：**对齐 → 算每个位置的 log p → 按 mask 挑着平均**。

### 第一段：右移一位对齐（前两行）

Week 8 的老规矩：位置 $t$ 的 logits 预测的是**下一个** token，也就是 `labels[t+1]`。所以：

- `logits[:, :-1, :]`：切掉最后一个位置的预测（它预测的 token 不在序列里）；
- `labels[:, 1:]`：切掉第一个 label（没有位置预测它）。

`[:, :-1, :]` 这种切片读法：逗号分三维，`: ` 保留整维，`:-1` 是"从开头到倒数第二个"。切完之后，第 $t$ 格的 logits 和第 $t$ 格的 label 正好对上——这就是 2.2 节预告的"统一切一刀"。

### 第二段：数值稳定的 log softmax（中间三行）

这三行和 Week 8 的 `cross_entropy` 是同一套拳法，快速复习：

1. **`shift_logits - shift_logits.max(dim=-1, keepdim=True).values`**：每行减去自己的最大值——`exp` 不会溢出，softmax 结果不变（Week 6 证明过这个不变性）。`.values` 是因为 `max` 返回的是 (最大值, 下标) 二元组，我们只要值。
2. **`shifted - shifted.exp().sum(dim=-1).log().unsqueeze(-1)`**：算 $\log p_i = \tilde{x}_i - \log \sum_j e^{\tilde{x}_j}$（$\tilde{x}$ 是减过最大值的 logits）——先算 exp 的和，取 log，再从每个分数里减掉。`.unsqueeze(-1)` 在末尾补一个长度为 1 的维度，让 `(B, T)` 能和 `(B, T, V)` 广播相减。
3. **`log_probs.gather(-1, shift_labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)`**：从每行的 $V$ 个 log p 里，**挑出 label 指定的那个**。`gather` 是"按下标取值"：`dim=-1` 沿最后一维挑，下标由第三个参数给。

这里藏着本周的**第一个 `clamp_min` 保险**：`shift_labels` 里有 `-100`（请假条），而 `gather` 拿 `-100` 当下标会直接越界崩溃。`clamp_min(0)` 的意思是"小于 0 的全抬到 0"——`-100` 变成 `0`，下标合法了。挑出来的这个值对不对？**无所谓**——它对应的位置马上会被 mask 乘成 0。先保证不崩，再保证不算，两步分开。

### 第三段：按 mask 挑着平均（最后三行）

```python
mask = shift_labels != -100
return -(picked * mask).sum() / mask.sum().clamp_min(1)
```

- **`mask = shift_labels != -100`**：得到一个布尔张量（True/False），"这个位置要不要计分"。
- **`picked * mask`**：逐位置相乘。布尔参与乘法时 True 当 1、False 当 0——请假条位置的 log p 被清零，response 位置原样保留。
- **`.sum()` 后取负再除以 `mask.sum()`**：总损失 = 所有计分位置的 $-\log p$ 之和，除以**计分位置的个数**（不是总长度！）。这就是 2.1 节那张图的公式：

$$
\text{loss} = -\frac{1}{|\{t : m_t = 1\}|} \sum_{t:\, m_t = 1} \log p_t(\text{label}_t)
$$

- **第二个 `clamp_min` 保险**：`mask.sum()` 是本批计分位置的总数。万一整批全是 `-100`（比如调试时喂错了数据），分母是 0，`0/0 = nan`，梯度一传整个模型就废了。`clamp_min(1)` 把分母抬到至少 1——此时分子本来就是 0，损失返回 0，不崩、不传毒。测试 `test_masked_cross_entropy_all_masked_is_safe` 专门检查这个死角。

> 💡 **你可能会问：两个 `clamp_min` 都是防呆，能不能省？**
>
> 不能，它们防的是两种不同的灾难。`clamp_min(0)` 防**崩溃**（下标越界，程序直接死）；`clamp_min(1)` 防**污染**（nan 顺着梯度流进所有参数，训练悄悄报废，你可能几天后才发现）。一个保命，一个保质量。

> ⚠️ **易踩坑：** 分母用 `mask.sum()` 而不是 `B * T`。如果除以全部位置数，prompt 占比高的 batch 损失会被"稀释"，梯度变小、学习变慢，而且损失大小会随 batch 里 prompt 比例忽大忽小——曲线都没法看。**只对在学的东西取平均**，这是 masked loss 的记账纪律。

### 测试是怎么验的

`test_masked_cross_entropy_ignores_prompt` 的做法值得读一遍：它用 `torch.log_softmax` 手算了一份参考答案——`-(lp[0, 1, 3] + lp[0, 2, 7]) / 2`——即"只取 shift 后 labels 为 3 和 7 的两格，取负平均"。你的实现要和这个手算值 `allclose`。这再次说明：**测试就是需求说明书**，读测试比自己闷头写更省时间。

现在去实现它，然后：

```bash
make sync
bash scripts/gpu_pytest.sh w16
```

预期输出：**4 passed**——本周测试全绿。三个函数（拼样本、码批次、掩码损失）全部到手。

> 📌 **划重点：** `masked_cross_entropy` = Week 8 交叉熵 + 三处改动：右移一位对齐（`[:, :-1, :]` 对 `[:, 1:]`）、`gather` 前 `clamp_min(0)` 防越界、最后除以 `mask.sum().clamp_min(1)` 只平均计分位置且防 0/0。

---

## 3.2 真刀真枪：`scripts/sft_example.py` 逐段走读

函数都绿了，但它们真的能让一个模型学会"听指令"吗？仓库里有一个**已在 GPU 服务器上真跑验证过**的脚本 `scripts/sft_example.py`，把 Week 4 的 BPE、Week 7 的 Transformer、Week 8 的训练、Week 9 的生成、本周的 SFT 三件套全串起来，讲一个完整的故事：

> 先预训练一个"只见过问答格式、但没人教它对答案负责"的小 LM → 测它在"回答"上的损失（应该很糟）→ 用 loss mask 做 200 步 SFT → 再测一次（应该骤降）→ 让它真的回答 `3+5=？`。

在 GPU 服务器上运行：

```bash
cd /root/stanford-cs336-study && /root/miniconda3/bin/python scripts/sft_example.py
```

下面逐段走读。脚本顶部用 `IMPL` 环境变量决定加载你的实现还是参考答案（Week 1 讲过的机制），默认 `reference`；你的 w16 全绿后可以自豪地加 `IMPL=llmlab`。

### 第 1 段：造数据

```python
def make_qa(n):
    pairs = []
    for _ in range(n):
        a, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        pairs.append((f"问题：{a}+{b}=？回答：", f"{a + b}"))
    return pairs

pretrain_text = "。".join(
    f"问题：{a}+{b}=？回答：{a + b}" for a, b in
    [(int(rng.integers(0, 10)), int(rng.integers(0, 10))) for _ in range(3000)]
)
sft_pairs = make_qa(200)
```

- `rng.integers(0, 10)` 每次随机抽一个 0–9 的数（`rng` 是 numpy 的随机数发生器，种子固定为 0，保证每次跑数据一样）。
- `f"问题：{a}+{b}=？回答："` 是 f-string：大括号里的变量会被替换成值。`a=3, b=5` 时得到 `问题：3+5=？回答：`。
- **预训练语料**：3000 条 `问题：x+y=？回答：z` 用 `。` 连成一大段文本流——注意 `z` 是正确答案，所以模型在预训练里**见过**这种格式，但它只是"接龙见过"，没人要求它对答案负责。
- **SFT 数据**：200 条 `(prompt, output)` 对，prompt 到 `回答：` 为止，output 就是那个一位或两位的答案。

`make_qa` 里 `_` 是"我不打算用这个循环变量"的惯用写法。

### 第 2 段：训一个小词表

```python
vocab, merges = bpe.train_bpe(pretrain_text, vocab_size=270, special_tokens=["<|endoftext|>"])
tok = bpe.Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])
```

Week 4 的成果直接复用：在预训练语料上训一个 270 的小词表（语料里只有数字、`问题：=？回答：`、句号这几个字符，合并几轮就到头了），带上特殊 token `<|endoftext|>`——2.2 节那脚"刹车"就是它的 id。

### 第 3 段：预训练一个迷你 LM

```python
data = np.array(tok.encode(pretrain_text), dtype=np.uint16)
model = transformer.TransformerLM(vocab_size=len(vocab), d_model=64, num_layers=2,
                                  num_heads=4, d_ff=192, max_seq_len=64).to(device)
opt = training.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
for step in range(300):
    x, y = training.get_batch(data, 32, 32, device=device, generator=gen)
    loss = training.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
```

整段都是 Week 8 的标准流水线：编码成 `uint16` 数组 → 建一个十几万参数的小 Transformer（d_model=64、2 层，比 Week 9 的还小）→ 用你写的 `AdamW` 训 300 步。注意损失用的是**普通的** `training.cross_entropy`——预训练阶段每个位置都学（包括"问题"部分），这正是 1.4 节描述的那种训练。300 步后 loss 降到很低，模型已经是个熟练的"接龙机器"。

### 第 4 段：SFT——本周的主角

先是一个评估小函数，衡量"模型在回答位置上的损失"（越低 = 越会给正确答案）：

```python
def eval_answer_loss(model, pairs, n=50):
    losses = []
    for prompt, output in pairs[:n]:
        sample = sft.tokenize_prompt_and_output(prompt, output, tok)
        ids = torch.tensor([sample["input_ids"]], device=device)
        labels = torch.tensor([sample["labels"]], device=device)
        with torch.no_grad():
            losses.append(sft.masked_cross_entropy(model(ids), labels).item())
    return float(np.mean(losses))
```

逐个新面孔：

- `torch.tensor([sample["input_ids"]], ...)`：外面多套一层列表，把一维 id 列表变成 `(1, T)` 的二维张量——模型要求输入带 batch 维（Week 7 的规矩）。
- `with torch.no_grad():`：**只评估不训练**，告诉 PyTorch "这段不用记账"（Week 1 的计算图不用画），省显存省时间。
- `.item()`：把只剩一个数的张量变成普通 Python 小数，好塞进列表求平均。

然后是微调循环——和普通训练循环长得**一模一样**，只有三处不同：

```python
before = eval_answer_loss(model, sft_pairs)
print(f"SFT 前回答损失：{before:.4f}")

opt2 = training.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
for step in range(200):
    batch_pairs = [sft_pairs[i] for i in rng.integers(0, len(sft_pairs), 8)]
    batch = sft.sft_collate([sft.tokenize_prompt_and_output(p, o, tok) for p, o in batch_pairs])
    ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    loss = sft.masked_cross_entropy(model(ids), labels)
    opt2.zero_grad(); loss.backward(); opt2.step()
after = eval_answer_loss(model, sft_pairs)
```

| 不同点 | 预训练（第 3 段） | SFT（本段） |
|---|---|---|
| 数据怎么来 | `get_batch` 从文本流随机切片 | 抽 8 条 (prompt, output)，逐个**拼样本**再 `sft_collate` 码齐 |
| 损失函数 | `cross_entropy`（每位置都学） | `masked_cross_entropy`（只学回答） |
| 学习率 | 3e-3 | 1e-3（微调更温柔，下一章讲为什么） |

循环体里那两行列表推导：`[sft_pairs[i] for i in rng.integers(...)]` 先随机抽 8 条样本；`[sft.tokenize_prompt_and_output(p, o, tok) for p, o in batch_pairs]` 把每条 (prompt, output) 拼成带请假条的字典——`for p, o in ...` 是同时拆包两个元素的遍历写法。剩下的 `zero_grad → backward → step` 五部曲，从 Week 2 用到现在，一个字没改。

### 第 5 段：看效果

```python
prompt = "问题：3+5=？回答："
ids = tok.encode(prompt)
out = generation.generate(model, ids, max_new_tokens=3, temperature=0,
                          max_context=64, device=device)
print(f"生成样例：{prompt}{tok.decode(out[len(ids):])}")
```

`temperature=0` 是贪心解码（Week 9：每步都挑概率最大的 token），`max_new_tokens=3` 因为答案最多两位数字加 eos 三个 token。`out[len(ids):]` 切掉 prompt 部分，只解码新生成的。

### 真实运行结果

这个脚本在 GPU 服务器上的真实输出（数字可能因环境略有出入）：

```text
预训练语料 N 字符；SFT 样本 200 条
预训练完成，loss <很低>
SFT 前回答损失：5.8217
SFT 后回答损失：0.0085（下降 ✅）
生成样例：问题：3+5=？回答：8
✅ 迷你 SFT 实验通过
```

（前两行随环境略不同：语料是 3000 条拼接，预训练 loss 会降到一个很低的值。关键数字是下面三个，全部来自真实运行。）

三个数字都值得盯住看：

1. **SFT 前回答损失 5.82**：预训练把模型喂成了熟练的接龙机器，但让它对"答案"负责，立刻露馅。5.82 什么概念？ppl $= e^{5.82} \approx 337$（Week 8：困惑度 = exp(交叉熵)）——词表才 270，等于它在答案位置上**比瞎猜还懵**（0–18 共 19 种可能答案，均匀瞎猜的 ppl 才 19）。为什么比瞎猜还差？因为它在预训练里学的是"文本流"，答案后面该接 `。` 接下一题它门儿清，但"这个位置的数字必须等于前两数之和"这件事，从来没人考核过它。
2. **SFT 后回答损失 0.0085**：200 步带 mask 的微调，ppl 降到 $e^{0.0085} \approx 1.009$——几乎笃定了。模型没变大、结构没改，**只是换了一种算损失的方式**。
3. **生成样例 `问题：3+5=？回答：8`**：它真的答了 8，而且输出 eos 就刹车——2.2 节那脚刹车也学到了。

> 📌 **AI 联系：** 这个一分钟跑完的实验，就是 ChatGPT 诞生故事的第一个章节。GPT-3 已经知识渊博（预训练），OpenAI 用人工标注的 prompt/response 对做 SFT 把它调教成 InstructGPT——行为巨变，模型结构零改动。第 4 章会接着讲：SFT 之后还差"对齐人类偏好"的一步，那是 Week 17-18 的强化学习。

> 💡 **你可能会问：SFT 前的回答损失为什么高达 5.82？预训练语料里答案不都是对的吗？**
>
> 对，语料里答案全对，模型也确实"见过"三千遍格式。但普通交叉熵考核的是**所有位置的平均水平**：一条样本里"问题：3+5=？回答："占了十几个 token，答案只占一两个。模型把格式部分学好后，平均 loss 已经很低，**答案位置的那点误差被平均掉了，根本形不成有效的学习压力**。loss mask 的本质就是：把这一两个关键位置从"被平均淹没"里捞出来，让全部梯度为它服务。

---

## 动手练习

1. 实现 `llmlab/sft.py` 的 `masked_cross_entropy`，sync 后跑 `bash scripts/gpu_pytest.sh w16`，确认 4 个测试全绿。
2. 在 GPU 服务器上跑 `IMPL=llmlab /root/miniconda3/bin/python scripts/sft_example.py`（你的实现版本），对照 3.2 节的真实输出：你的"SFT 前/后回答损失"分别是多少？
3. 改实验：把 SFT 循环里的 `masked_cross_entropy` 换成 `training.cross_entropy`（即不做 mask，prompt 也学），回答损失还会降吗？生成 `问题：3+5=？回答：` 时会发生什么？（改 `scripts/sft_example.py` 的副本玩，别动原脚本。）

## 参考答案

第 1 题实现见 `reference/sft.py` 同名函数（卡住 20 分钟再看）。

第 2 题：应和 3.2 节一致——前 5.82、后 0.0085 附近，生成样例答 8。若"后"没有显著下降，优先检查：labels 是否真把 prompt 置了 `-100`、collate 的填充位 labels 是否也是 `-100`、右移一位有没有切对。

第 3 题：回答损失通常**也会降**（这个玩具任务太简单，格式信号和答案信号高度相关），但两个副作用会现身：一是收敛更慢/最终损失更高（梯度被 prompt 分走）；二是生成时更容易出现"答完 8 不停下、继续自问自答"的毛病——这正是 1.4 节的预言。任务越复杂（答案长、格式多变），不 mask 的劣势越大。

---

模型会回答了，但"会回答"就够了吗？怎么系统地评估一个微调后的模型、微调又有哪些坑？本周收官章见。

👉 **[第 4 章：评估与常见坑](./04-评估与常见坑.md)**
