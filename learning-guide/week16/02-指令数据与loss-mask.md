# 第 2 章：指令数据与 loss mask

> 本章你将：
> - 看懂 loss mask 的逐 token 示意图：哪些位置算损失、哪些不算；
> - 实现 `tokenize_prompt_and_output`：把一对 (prompt, response) 拼成带 `-100` 请假条的训练样本（Python 列表拼接、`[-100] * n` 现讲）；
> - 实现 `sft_collate`：把一批长短不一的样本填充（padding）成整齐的张量批次（`torch.full` 现讲）；
> - 跑 `bash scripts/gpu_pytest.sh w16`，先绿两个测试。

---

## 2.1 先看全貌：一条样本的解剖图

上一章立下了约定：prompt 位置的 labels 填 `-100`（请假条），response 位置保留真实 token id。把它画成图，就是本周的"一图流"：

![SFT 的损失掩码（loss mask）：只在回答部分计算损失](../../figures/out/w16d1_loss_mask.png)

读图三步：

1. **上面一行是 token**：一条拼接好的样本 `问题：1+1=？回答：2`，前 8 个 token（灰色）是 prompt，后 4 个（绿色）是 response；
2. **下面一行是 mask**：prompt 位置 mask = 0，response 位置 mask = 1——这就是 labels 里 `-100` 换算过来的"是否计分"；
3. **底部公式**：损失只对 mask = 1 的 token 求 $-\log p$。模型在 `问` 后面接什么都无所谓，但在 `回答：` 后面**必须**越来越倾向于接 `2`。

本章的任务就是把这张图变成代码。分两步：先把**一条**样本拼对（2.2 节），再把**一批**样本码齐（2.3 节）。

---

## 2.2 拼一条样本：`tokenize_prompt_and_output`

打开战场 `llmlab/sft.py`，第一个函数：

```python
def tokenize_prompt_and_output(prompt: str, output: str, tokenizer,
                               eos_token: str = "<|endoftext|>") -> dict:
    """把一对 (prompt, output) 拼成训练样本。"""
    raise NotImplementedError("TODO: Week 16 —— 拼样本")
```

参考答案（`reference/sft.py`）只有四行，我们逐行拆：

```python
prompt_ids = tokenizer.encode(prompt)
output_ids = tokenizer.encode(output + eos_token)
input_ids = prompt_ids + output_ids
labels = [-100] * len(prompt_ids) + output_ids
return {"input_ids": input_ids, "labels": labels}
```

**第 1 行**：用 Week 4 写的 `Tokenizer.encode` 把 prompt 文本变成 id 列表。比如 `"AB"` 变成两个 id。

**第 2 行**：response 也编码，但注意字符串拼接 `output + eos_token`——先把结束标记 `<|endoftext|>` 接在回答尾巴上，再一起编码。也就是说，response 的最后一个 token 永远是 eos。

为什么非要加 eos？想想生成阶段（Week 9）：模型一个 token 一个 token 往外蹦，**它得知道什么时候该停**。如果训练数据里的回答从来没有"到此结束"的标记，模型就永远学不会"答完就闭嘴"，只会一直续写下去。eos 就是教模型"刹车"的那脚油门……不对，那脚刹车。它是 response 的一部分，所以**参与损失**——模型必须为"在答案后面输出 eos"负责。

**第 3 行**：`prompt_ids + output_ids`——Python 列表的 `+` 是**拼接**，不是相加。`[1, 2] + [3, 4]` 得到 `[1, 2, 3, 4]`。拼出来的 `input_ids` 就是喂给模型的完整序列。

**第 4 行**：本章的精华。拆开看：

- `[-100] * len(prompt_ids)`：列表的 `*` 是**重复**。`[-100] * 3` 得到 `[-100, -100, -100]`——prompt 有几个 token，就发几张请假条；
- 再 `+ output_ids`：response 部分保留真实 id（含末尾的 eos）。

于是 `labels` 和 `input_ids` 等长，逐位置对齐：prompt 段是 `-100`，response 段是真值。

**第 5 行**：打包成字典返回。测试 `test_tokenize_masks_prompt` 用字符级玩具分词器检查：`"AB"` + `"CD"` 拼出 5 个 id，前 2 个 labels 是 `-100`，后 3 个和 input_ids 一致，最后一位是 eos 的 id 999——和你的实现对照，严丝合缝才算对。

> 💡 **你可能会问：为什么 labels 的 response 段直接抄 input_ids，不用"右移一位"？**
>
> 好问题——说明你 Week 8 学得扎实。Week 8 里 `x` 和 `y` 确实是错开一位的两个张量。但本周的 labels 不是"提前对齐好的目标"，而是"**每个位置的身份证明**"（这位置是不是 response）。真正的右移对齐发生在下一章的 `masked_cross_entropy` 里，那时会统一 `labels[:, 1:]` 切一刀。先记住：**本函数只管标记身份，不管对齐。**

---

## 2.3 码齐一批样本：`sft_collate`

模型训练是按 batch（一批）走的：Week 8 的 `get_batch` 一次取 `(B, T)` 的张量。但指令数据有个天然的麻烦——**每条样本长短不一**：有的问题三言两语，有的回答长篇大论。张量是矩形，塞不下参差的序列。

标准解法叫**填充（padding）**：把本批所有样本补齐到同一长度——短的后面垫上占位符。这个"把一摞样本整理成张量"的函数，在 PyTorch 生态里的行话叫 **collate 函数**（collate 本意就是"整理装订"）。

看参考答案：

```python
def sft_collate(batch: list[dict], pad_id: int = 0) -> dict:
    """把一批不等长样本右对齐填充到同一长度。"""
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        input_ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(x["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "labels": labels}
```

逐行讲（注释里 docstring 说的"右对齐"其实是"内容靠左、填充靠右"，别被措辞绕晕，看代码行为）：

1. **`max(len(x["input_ids"]) for x in batch)`**：找出本批最长样本的长度。括号里是一个**生成器表达式**——可以理解为"边遍历边产出 `len(...)` 的懒列表"，`max` 直接消费它，不用真的造出中间列表。
2. **`torch.full((B, max_len), pad_id, dtype=torch.long)`**：造一个 $B$ 行 $T$ 列的张量，**每个格子预先填满 `pad_id`**。`torch.full` 就是"fill 满"的意思（Week 1 学过 `torch.tensor` 从列表造，这个是"造一块统一值的地"）。`dtype=torch.long` 指定整数型——token id 是整数，这是 Week 1 的老规矩。
3. **labels 那张则预先填满 `-100`**：填充位置当然也不参与损失——请假条先发满全场。
4. **`for i, x in enumerate(batch)`**：`enumerate` 是"边遍历边给序号"，`i` 是第几条样本、`x` 是样本本身。
5. **`input_ids[i, :n] = torch.tensor(x["input_ids"], ...)`**：把第 `i` 行的**前 `n` 列**写进真实内容。`[i, :n]` 是切片赋值：逗号前选行、`:n` 表示"第 0 列到第 n-1 列"。`n` 之后的格子保持 `pad_id` 不动——填充就是这么来的。
6. labels 同理：真值写进前 `n` 列，后面的 `-100` 占位符原地保留。

效果（测试 `test_sft_collate_padding` 里的例子，纯文本示意）：

```text
样本 0: input_ids [1, 2, 3]  labels [-100, 2, 3]
样本 1: input_ids [4, 5]     labels [4, 5]
                ↓ sft_collate(pad_id=0)
input_ids 张量 (2, 3):  [[1, 2, 3],     labels 张量 (2, 3):  [[-100, 2, 3],
                        [4, 5, 0]]                            [4, 5, -100]]
                            ↑ 填充位                                  ↑ 填充位也是请假条
```

> ⚠️ **易踩坑：** 填充位到底填什么，两个张量**不一样**：`input_ids` 填 `pad_id`（一个合法的 token id，因为模型前向时这些位置真的会过一遍网络，填 -100 会直接下标越界）；`labels` 填 `-100`（损失不理它们）。记反了的话：要么崩溃（input_ids 里出现 -100 查表越界），要么偷偷学坏（labels 里填了 pad_id，模型被逼着学"回答完了再输出几个 0 号 token"）。

> 📌 **AI 联系：** 真实 SFT 框架里还有一个选择叫 **packing（打包）**：不做 padding，而是把好多条短样本首尾相接塞满整个上下文窗口，省算力。代价是要小心"别让模型跨样本偷看"（注意力掩码要跟着改）。我们的 padding 版本简单直观，是先学会走路的那一步；packing 是跑起来以后的优化，知道有这个词就行。

---

## 2.4 现在动手：先绿两个测试

把 `llmlab/sft.py` 里前两个函数的 `raise NotImplementedError(...)` 换成你的实现，然后：

```bash
make sync
bash scripts/gpu_pytest.sh w16
```

预期：`test_tokenize_masks_prompt` 和 `test_sft_collate_padding` 变绿，剩两个 `masked_cross_entropy` 的测试还红——那是下一章的活儿。

> 📌 **划重点：** 拼样本 = prompt 编码 + response 连 eos 编码，labels 里 prompt 段发请假条 `-100`；码批次 = 先按最长样本造两张"预填占位符"的张量，再逐条把真实内容写进前几列。input_ids 的占位符是 `pad_id`，labels 的占位符是 `-100`，别记反。

---

## 动手练习

1. 实现 `llmlab/sft.py` 的 `tokenize_prompt_and_output` 和 `sft_collate`，sync 后跑 `bash scripts/gpu_pytest.sh w16`，确认前两个测试变绿。
2. 纸笔题：prompt 编码后是 5 个 id，response 编码后（含 eos）是 3 个 id。写出 `input_ids` 和 `labels` 各自的长度，以及 labels 中 `-100` 的个数和位置。
3. 思考题：如果把第 2 行改成 `output_ids = tokenizer.encode(output)`（不加 eos），`labels` 的长度会变吗？训练出来的模型在生成时会有什么毛病？

## 参考答案

第 1 题实现见 `reference/sft.py` 同名函数（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：`input_ids` 长 $5 + 3 = 8$；`labels` 也长 8；前 5 个位置是 `-100`，后 3 个位置是 response 的真实 id。

第 3 题：`labels` 长度照样 = `len(input_ids)`（prompt 5 + response 3 = 8），形式上不会变。但模型从没学过"答案后面该输出 eos"，生成时答完 `8` 不会刹车，会继续顺着话茬往下续写——1.4 节那个"自问自答"的毛病就是这么来的。

---

样本拼好了、批次码齐了，还差最后一块：损失函数本身——怎么让交叉熵"看见 `-100` 就跳过"。

👉 **[第 3 章：动手实战——SFT 小模型](./03-动手实战-SFT小模型.md)**
