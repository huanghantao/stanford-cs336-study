# 第 2 章：采样策略——温度与 top-p

> 本章你将：
> - 亲眼看到贪心解码（greedy decoding）的"复读机"毛病；
> - 把 Week 6 的 softmax 升级成带温度的版本，理解温度这个"保守↔发疯"旋钮；
> - 从零学会**累积概率**，并据此实现 top-p（核采样）截断；
> - 用 `torch.multinomial` 按概率抽一个 token，并搞懂 `generator` 参数管什么。

---

## 2.1 贪心的毛病：复读机

上一章的贪心分支就一行：`logits.argmax().item()`——永远选分数最高的那个。听起来很合理：模型觉得谁最可能，就选谁呗。

真跑起来你会发现一个灾难：**贪心模型很容易变成复读机。** 原因想一步就通——贪心是**确定性**的：同样的上文，永远蹦出同样的下一个 token。一旦它蹦出的新 token 让上文回到了"似曾相识"的状态，后面的轨迹就和上次一模一样，于是：

```text
the cat sat on the mat and the cat sat on the mat and the cat sat on the mat and ...
```

"每次局部最优，全局却陷进循环"——这是贪心算法的经典宿命。而且语言本身是有分叉的："the cat sat on the ___"后面，mat、couch、log 都说得通。永远只走最宽的那条路，写出来的东西就千篇一律、无聊透顶。

> 📌 **AI 联系：** 你调聊天机器人 API 时见过的 `temperature` 参数，就是本章要实现的东西。ChatGPT 网页版不给你调，是因为它后台已经设好了一个"既不死板也不发疯"的值。API 文档里常见的 `top_p` 也是本章内容。学完这一章，那几个参数对你再也不是黑话。

解法思路：**别总选第一名，按概率抽签。** 第二名有 20% 的概率，那就真给它 20% 的机会。这样轨迹有了变化，复读循环自然被打破。但"按概率抽"要想清楚两件事：**分布的形状要不要调**（温度），**长尾的垃圾候选要不要切掉**（top-p）。本章把这两件事各做成一个函数。

---

## 2.2 温度：给 softmax 装个旋钮

Week 6 第 1 章你写过数值稳定的 softmax：

$$
p_i = \frac{\exp(z_i)}{\sum_j \exp(z_j)}
$$

它把任意一组打分（logits）变成和为 1 的概率分布。**温度（temperature）**就是在取指数之前，先把 logits 除以一个数 $T$：

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

想想除法的后果：

- **$T < 1$（降温）**：logits 被放大。第一名和第二名的差距拉大，$\exp$ 又会把差距指数级放大——分布变**尖锐**，第一名通吃，模型更"自信"、更保守。$T \to 0$ 的极限就是贪心。
- **$T > 1$（升温）**：logits 被压缩。大家的分数挤到一起，分布变**平坦**，冷门候选也分到了像样的概率——模型更"随机"、更有惊喜（也更容易胡说八道）。
- **$T = 1$**：不动，就是原始 softmax。

![同一组 logits 在三个温度下的采样分布](../../figures/out/w09d1_temperature.png)

看这张图：同一组 logits（"的"最高，"宇"最低），$T=0.5$ 时"的"独占 83%，$T=1.0$ 时 56%，$T=2.0$ 时只剩 37%——冷门词的机会肉眼可见地涨上来了。

代码只有四行（参考答案 `reference/generation.py`）：

```python
def softmax_with_temperature(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """带温度的 softmax：logits 先除以温度。

    温度 < 1 分布变尖锐（更自信），> 1 变平坦（更随机）。
    """
    scaled = logits / temperature
    scaled = scaled - scaled.max(dim=-1, keepdim=True).values
    ex = scaled.exp()
    return ex / ex.sum(dim=-1, keepdim=True)
```

逐行讲：

1. **`scaled = logits / temperature`**：除温度，旋钮生效。
2. **`scaled = scaled - scaled.max(dim=-1, keepdim=True).values`**：Week 6 的老朋友——**减最大值防溢出**。`exp(1000)` 会直接爆成 `inf`，而 softmax 里所有数同减一个常数结果不变（分子分母的 $\exp(c)$ 约掉），所以先减掉最大值，让最大的数变成 0，其余都是负数，`exp` 出来全在 $(0, 1]$ 里，稳稳的。`dim=-1` 指"沿最后一维（词表维）取最大"，`keepdim=True` 保持形状可广播；`.values` 是因为 `max` 返回 `(最大值, 下标)` 二元组，我们只要值。
3. **`ex = scaled.exp()`**：逐元素取 $\exp$。
4. **`return ex / ex.sum(dim=-1, keepdim=True)`**：除以总和，归一化成概率。

测试把三种温度都验了（`test_temperature_sharpens`）：$T=0.5$ 时第一名概率比 $T=1$ 高、$T=2$ 时比 $T=1$ 低、$T=10^{-3}$ 时第一名概率超过 0.999（几乎 one-hot，约等于贪心）。

> 💡 **你可能会问：温度能是 0 吗？**
>
> 不能除——`logits / 0` 就炸了。所以 `generate` 里把 `temperature == 0` 单独写成贪心分支（上一章见过）：温度 0 的**数学极限**就是 argmax，代码里直接用 argmax 实现它。调用方传 0 表示"我不要随机"。

---

## 2.3 top-p：只保留"攒够 p 概率"的最小词集

温度解决了"形状"，还有个"长尾"问题：词表几万个 token，尾巴上总躺着一堆概率 0.001% 的离谱候选。温度一升高，它们分到的概率也跟着涨，偶尔会抽中一个完全不搭界的词，句子当场翻车。

**top-p 采样（nucleus sampling，核采样）**的思路：从概率最高的开始往下加，**加到累积概率刚够 p 就停**，剩下的全部砍掉（概率归零），再重新归一化。

这里冒出一个新词：**累积概率（cumulative probability）**。现讲，只要一句话——把概率从大到小排好，从头开始挨个加，加到第 $k$ 个时的和，就叫"前 $k$ 个的累积概率"。比如 `[0.5, 0.3, 0.15, 0.05]`，累积概率依次是 0.5、0.8、0.95、1.0。它的含义很直白："答案落在前 $k$ 个候选里"的总把握。

![top-p = 0.8 的核采样示意](../../figures/out/w09d2_top_p.png)

看图：蓝柱是按概率从高到低排好的候选，红线是累积概率。$p=0.8$ 的虚线画在那——前三个词（"的""是""在"）攒到 0.80 刚好够线，于是保留它们；"我""了""和""就"（灰柱）全部砍掉。这叫"**攒够 80% 概率的最小词集**"。

对比一下它的老对手 top-k（固定保留前 k 个）：分布很集中时 top-k 会硬塞进一些垃圾候选凑数，分布很平坦时又可能把合理候选切掉。top-p 按"概率总账"来切，集中时保留得少、平坦时保留得多——**自适应**。这就是为什么现代 API 普遍暴露 `top_p` 而不是 `top_k`。

---

## 2.4 实现 `top_p_filter`：五步走完

参考答案（`reference/generation.py`）：

```python
def top_p_filter(probs: torch.Tensor, p: float) -> torch.Tensor:
    """top-p（核采样）截断：只保留累积概率达到 p 所需的最小 token 集合，其余置零后重新归一化。"""
    if p >= 1.0:
        return probs
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    cumsum = sorted_probs.cumsum(dim=-1)
    # 累积概率超过 p 的（不含第一个超过的）都不要：
    # 先把 cumsum 右移一位（第一个永远保留），再与 p 比较
    keep = (cumsum - sorted_probs) < p
    filtered = sorted_probs * keep
    # 散回原来的顺序
    out = torch.zeros_like(probs).scatter(-1, sorted_idx, filtered)
    return out / out.sum(dim=-1, keepdim=True)
```

逐行走（拿 `probs = [0.5, 0.3, 0.15, 0.05]`、`p = 0.8` 当例子，跟着算一遍）：

1. **`if p >= 1.0: return probs`**：p 是 1（保留 100% 概率）等于不切，原样返回——"什么都不做"的快捷分支。
2. **`probs.sort(dim=-1, descending=True)`**：沿最后一维**从大到小**排序。返回两个张量：`sorted_probs`（排好的值 `[0.5, 0.3, 0.15, 0.05]`）和 `sorted_idx`（每个值原来的下标，这里是 `[0, 1, 2, 3]`，打乱时就有用了）。为什么要记住下标？因为砍完还要**散回原位**——调用方指望输出和输入的 token 顺序一致。
3. **`cumsum = sorted_probs.cumsum(dim=-1)`**：**累积求和（cumulative sum）**，就是 2.3 节讲的"挨个加"：`[0.5, 0.8, 0.95, 1.0]`。
4. **`keep = (cumsum - sorted_probs) < p`**：全函数最妙的一行。`cumsum - sorted_probs` 是"**不算自己**，前面已经攒了多少"：`[0, 0.5, 0.8, 0.95]`。和 p 比较："前面的还不够 p"才保留自己——
   - 第 1 个：前面攒了 0 < 0.8 → 保留（第一名永远保留，哪怕它自己就超过了 p）；
   - 第 2 个：前面攒了 0.5 < 0.8 → 保留；
   - 第 3 个：前面攒了 0.8，**不小于** 0.8 → 砍掉！等等，0.5+0.3=0.8 已经够了，第三个 0.15 确实不要了；
   - 第 4 个：0.95 ≥ 0.8 → 砍。
   
   这个"右移一位再比较"的小技巧，保证了**刚好过线的那一个被保留、它后面的才砍**。
5. **`filtered = sorted_probs * keep`**：`keep` 是布尔张量（True/False），参与乘法时 True 当 1、False 当 0——被砍的位置概率归零：`[0.5, 0.3, 0, 0]`。
6. **`torch.zeros_like(probs).scatter(-1, sorted_idx, filtered)`**：`zeros_like` 造一个和输入同形状的全零张量；`scatter`（"撒"）按 `sorted_idx` 把 `filtered` 的值撒回原来的下标处——排序打乱的顺序被还原。（本例下标本来就是 `[0,1,2,3]`，撒回去没变；如果输入是乱序的，这一步就是关键。）
7. **`return out / out.sum(...)`**：砍掉长尾后总和不到 1 了，重新归一化：`[0.625, 0.375, 0, 0]`。

和测试对一下账（`test_top_p_filter`）：输入 `[0.5, 0.3, 0.15, 0.05]`、p=0.8，期望输出 `[0.625, 0.375, 0.0, 0.0]`——正是我们手算的结果。还有一个贴心的边界测试 `test_top_p_keeps_at_least_one`：`[0.9, 0.05, 0.05]` 配 p=0.1，输出 `[1.0, 0, 0]`——**第一名哪怕自己就爆了 p，也永远保留**，不然分布就空了，无从抽起。这正是第 4 步那个"右移"保证的。

> ⚠️ **易踩坑：** 砍完一定记得**重新归一化**（最后那行除法）。忘了它，`probs` 总和只有 0.8，传给 `torch.multinomial` 行为就未定义了。另外注意 `top_p_filter` 输入是**概率**（softmax 之后），不是 logits——顺序永远是：温度 softmax → top-p → 采样。

---

## 2.5 `sample_token`：真的会"按运气"抽一个

最后一块积木：手里有一个概率分布，怎么抽出**一个** token？

```python
def sample_token(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    """按概率分布抽一个 token id。"""
    return torch.multinomial(probs, num_samples=1, generator=generator).item()
```

两个新面孔：

- **`torch.multinomial(probs, num_samples=1, generator=...)`**：multinomial 是"多项分布"的意思，你可以把它想成**按面积抽签**：把 `[0, 1]` 区间按概率切成段（0.5、0.3、0.15、0.05），往区间里丢一个均匀随机数，落在哪段就抽中哪个下标。`num_samples=1` 只要一个。
- **`generator`**：torch 的**随机数发生器（generator）**——一个独立的"骰子"。`torch.Generator().manual_seed(0)` 造一个种子为 0 的骰子：种子相同，以后每次掷的结果序列完全相同（**可复现**）；不传 generator 就用全局骰子，每次跑结果可能不一样。调试和写测试时可复现太重要了，测试 `test_sample_respects_probs` 就是这么干的：概率全押在 id=2 上，带种子的骰子抽 10 次，次次都是 2。

`.item()` 老朋友了：把形状 `(1,)` 的张量拆包成 Python 整数。

> 💡 **你可能会问：既然要随机，为什么不直接用 numpy 的 random.choice？**
>
> 可以，但 `torch.multinomial` 直接吃张量、能在 GPU 上跑、还能接 torch 的 generator 体系（和 `get_batch` 用的是同一套骰子）。全流程留在 torch 里，设备一致、种子管理一致，少一层转换就少一类 bug。

> 📌 **划重点：** 贪心会复读，所以要按概率抽样。温度 $T$ 调分布形状：$<1$ 尖锐保守，$>1$ 平坦放飞，$0$ 就是贪心（单独分支，不能真除）。top-p 按**累积概率**切掉长尾，保留"攒够 p 的最小词集"，切完重新归一化。三步曲顺序：温度 softmax → top-p → multinomial 采样。

---

## 动手练习

1. 实现 `llmlab/generation.py` 的 `softmax_with_temperature` / `top_p_filter` / `sample_token`，sync 后跑 `bash scripts/gpu_pytest.sh w09`——本周 9 个测试应该**全部变绿**（上一章的 3 个 + 本章的 6 个）。
2. 纸笔题：`probs = [0.4, 0.3, 0.2, 0.1]`，`p = 0.75`。手算 `top_p_filter` 的输出（提示：先排序，再算"不含自己的累积"，和 0.75 比）。
3. 思考题：温度调到 100，分布会变成什么样？温度 0.01 呢？这两种极端下，top-p 还有必要吗？

## 参考答案

第 1 题实现见 `reference/generation.py` 同名函数（卡住 20 分钟再看）。

第 2 题：已是有序；累积 `[0.4, 0.7, 0.9, 1.0]`；"不含自己的累积" `[0, 0.4, 0.7, 0.9]`，和 0.75 比 → 保留前三个（0 < 0.75、0.4 < 0.75、0.7 < 0.75），砍掉 0.1。归一化：`[0.4, 0.3, 0.2] / 0.9 ≈ [0.444, 0.333, 0.222, 0]`。

第 3 题：$T=100$ 时 logits 几乎被压平成全 0，softmax 出来接近**均匀分布**——每个词机会均等，生成内容基本是乱码，此时 top-p 几乎等于"随机保留前 p 比例的词表"，救不回来。$T=0.01$ 时分布接近 one-hot（第一名概率约 1），top-p 无论怎么设都只剩第一名——切了个寂寞。**两个旋钮要搭配着用**：温度管形状，top-p 管长尾。

---

生成的问题解决了。下一个问题顺理成章：两个模型都说自己会讲故事，**谁讲得好**？下一章把 Week 8 学过的困惑度捡起来，变成一把能互相比较的尺子。

👉 **[第 3 章：困惑度评估](./03-困惑度评估.md)**
