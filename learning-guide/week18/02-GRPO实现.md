# 第 2 章：GRPO 实现

> 本章你将：
> - 实现 `sequence_logprobs`：把模型对一整段回答的 log 概率加总（Week 8 交叉熵的近亲）；
> - 实现 `clip_surrogate_loss`：把 Week 17 的 clip 思想落成三行代码；
> - 实现 `k3_kl`：一个只需要样本 log 概率、永远非负的 KL 估计；
> - 用 `grpo_loss` 把三板斧拼起来，跑绿 `bash scripts/gpu_pytest.sh w18` 的全部 9 个测试。

---

## 2.1 本周零件总览

第 1 章已经搞定了优势 $A$。要算出能 `backward()` 的损失，还差四块（都在 `llmlab/grpo.py`）：

| 函数 | 回答的问题 |
|---|---|
| `sequence_logprobs` | 模型给"这一整段回答"的 log 概率是多少？ |
| `clip_surrogate_loss` | 步子迈多大？超了 1±ε 就截停（PPO 的 clip） |
| `k3_kl` | 新策略跑偏参考模型多远？（只用手头样本估计） |
| `grpo_loss` | 总损失 = 裁剪目标损失 + β · KL 惩罚 |

四个函数都不超过三行，但每一行都有讲究。逐个来。

---

## 2.2 `sequence_logprobs`：给整段回答打个总分

强化学习里，奖励是发给**一整段回答**的（答对 1 分），可模型输出的是**每个位置**的概率分布。要算"这段回答的总概率"，得把每位置的 log 概率加起来：

$$
\log \pi(\text{回答}) = \sum_{t=1}^{T} \log \pi(\text{token}_t \mid \text{上文})
$$

为什么是加 log 而不是乘概率？因为概率连乘会变成 $0.1^{50}$ 这种天文小数字，直接下溢成 0；log 把乘法变加法，数值又稳又舒服（这个手法你从 Week 6 的 softmax 起就见过了）。

参考答案（`reference/grpo.py`）：

```python
def sequence_logprobs(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """模型给一整段 token 序列的 log 概率：把每位置正确 token 的 log p 加起来。

    logits: (T, V)（位置 t 预测 ids[t]，即外部已做好移位对齐）；ids: (T,)。
    """
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    log_probs = shifted - shifted.exp().sum(dim=-1).log().unsqueeze(-1)
    return log_probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1).sum()
```

逐行讲：

1. **`shifted = logits - logits.max(dim=-1, keepdim=True).values`**：每行减去自己的最大值——**数值稳定的 log-softmax 第一步**，和 Week 6 的 softmax、Week 8 的交叉熵同一套写法（回忆：`logits` 是模型对每个候选 token 的打分，减最大值不改变 softmax 结果，但防止 exp 溢出）。`.values` 是因为 `torch.max` 返回 `(最大值, 下标)` 二元组，我们只要值。
2. **`log_probs = shifted - shifted.exp().sum(dim=-1).log().unsqueeze(-1)`**：套公式 $\log \text{softmax}(x_i) = x_i - \log \sum_j e^{x_j}$（减过最大值后可以直接这么算，不会溢出）。`unsqueeze(-1)` 在末尾补一个长度 1 的维度，让 `(T,)` 的标量和 `(T, V)` 的张量能广播相减。
3. **`log_probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1).sum()`**——三个动作：
   - `gather(-1, ...)`：**按下标取值**。`log_probs` 形状 `(T, V)`，每行有 $V$ 个候选 token 的 log 概率；`gather` 按 `ids` 给出的下标，从每行里**挑出实际生成的那个 token** 的 log 概率。`ids.unsqueeze(-1)` 把 `(T,)` 变成 `(T, 1)`，是 gather 要求的形状。
   - `squeeze(-1)`：把刚才补出来的长度 1 维度再挤掉，回到 `(T,)`。
   - `.sum()`：$T$ 个位置的 log 概率加起来，得到整段回答的总 log 概率（一个标量）。

> 💡 **你可能会问：这和 Week 8 的交叉熵是不是一回事？**
>
> 亲兄弟。交叉熵 = $-$（正确 token 的 log 概率的平均）；这里是 $+$（实际 token 的 log 概率的**总和**）。同样是"先 log_softmax 再按 id 取值"，只是一个取负平均、一个取正求和——因为 SFT 要"逐位置教学"，RL 要"给整段回答记总账"。

测试 `test_sequence_logprobs` 就是拿 `torch.log_softmax` 手算对照：你的结果必须等于 `lp[0, 0] + lp[1, 1]`——第 0 个位置选了 token 0、第 1 个位置选了 token 1，两个 log 概率加起来。

---

## 2.3 `clip_surrogate_loss`：把 Week 17 的 clip 落成代码

回忆 [Week 17 第 4 章](../week17/04-PPO与clip思想.md)：新旧策略的概率比

$$
\text{ratio} = \frac{\pi_{\text{新}}(\text{回答})}{\pi_{\text{旧}}(\text{回答})} = \exp(\log \pi_{\text{新}} - \log \pi_{\text{旧}})
$$

衡量"这一步更新把概率改了多少"。PPO 的目标是 $\text{ratio} \times A$，但裸用会被个别大 ratio 带飞（一步迈太大就回不来），所以把 ratio 裁剪到 $[1 - \varepsilon, 1 + \varepsilon]$，并取两种算式中**更保守（更小）**的那个：

$$
\text{loss} = -\text{mean}\Big(\min\big(\text{ratio} \cdot A,\ \text{clip}(\text{ratio}, 1-\varepsilon, 1+\varepsilon) \cdot A\big)\Big)
$$

参考答案：

```python
def clip_surrogate_loss(new_logprobs: torch.Tensor, old_logprobs: torch.Tensor,
                        advantages: torch.Tensor, clip_eps: float = 0.2) -> torch.Tensor:
    ratio = (new_logprobs - old_logprobs).exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages
    return -torch.minimum(unclipped, clipped).mean()
```

逐行讲：

1. **`ratio = (new_logprobs - old_logprobs).exp()`**：log 域相减 = 概率域相除，`.exp()` 换回来。`old_logprobs` 是**采样那一刻**的旧模型算的（存起来不动），`new_logprobs` 是当前模型算的（带着梯度，是要优化的）。
2. **`unclipped = ratio * advantages`**：裸目标。
3. **`clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages`**：`clamp(a, b)` 把数值夹到 $[a, b]$ 区间——超出部分直接拍平，这就是"裁剪"。
4. **`-torch.minimum(unclipped, clipped).mean()`**：`torch.minimum` 逐元素取较小值（悲观主义：两种算法哪个更不激进就用哪个），取平均后加负号——梯度下降是最小化，而我们要**最大化**目标。

两个测试把这个函数钉得死死的，值得读一遍：

- `test_clip_surrogate_no_change`：new == old → ratio = 1 → loss = $-\text{mean}(A)$（没更新时，损失就是负的平均优势）；
- `test_clip_surrogate_clips`：ratio = 2（远超 $1 + 0.2 = 1.2$）、$A = 1$ → $\min(2 \times 1,\ 1.2 \times 1) = 1.2$ → loss = $-1.2$。**哪怕新模型把概率翻了倍，奖励也只按 1.2 倍记功**——这就是 clip 的"刹车"。

> ⚠️ **易踩坑：** `torch.minimum`（逐元素取小）不是 `torch.min`（求整个张量的最小值），也不是 `min()`（Python 内置）。写错测试立刻红。

---

## 2.4 `k3_kl`：永远非负的 KL 估计

回忆 [Week 17 第 3 章](../week17/03-KL散度-别跑太远.md)：KL 散度衡量两个分布差多远，RLHF 用它来"拉住"策略模型、别为了刷奖励跑飞（reward hacking）。精确 KL 需要对**整个词表**求和 $\sum_x p(x) \log \frac{p(x)}{q(x)}$；但 GRPO 每步只有手头上这 $G$ 个采样出来的回答，怎么办？

用 **k3 估计**：对每个样本算

$$
\text{k3} = e^{\log r} - \log r - 1, \qquad \text{其中 } \log r = \log \pi_{\text{ref}} - \log \pi_{\text{新}}
$$

它和精确 KL 的关系一句话：**k3 是 $\text{KL}(\pi_{\text{新}} \| \pi_{\text{ref}})$ 的一个采样估计**——不需要遍历全部候选，只用采样到的样本的 log 概率；数学上可以证明它的期望就是真 KL（证明留给有兴趣的读者）。

它还有一个特别适合当惩罚项的性质：**永远非负**。因为对任何实数 $x$ 都有 $e^x \geq 1 + x$（指数曲线永远在切线上方），所以 $e^{\log r} - \log r - 1 \geq 0$，等号只在 $\log r = 0$（新旧分布一样）时成立。

参考答案：

```python
def k3_kl(new_logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """KL(新策略 ‖ 参考策略) 的 k3 估计：exp(log r) − log r − 1，其中 log r = ref − new。"""
    log_r = ref_logprobs - new_logprobs
    return (log_r.exp() - log_r - 1).mean()
```

测试 `test_k3_kl_hand_computed` 的手算值得跟一遍：new $= \log 0.6$，ref $= \log 0.5$，则

$$
\log r = \log 0.5 - \log 0.6 = \log \tfrac{5}{6} \approx -0.1823 \quad\Longrightarrow\quad \text{k3} = \tfrac{5}{6} + 0.1823 - 1 \approx 0.0157
$$

新策略把概率从 0.5 推到 0.6（涨了 20%），KL 惩罚 0.0157——小幅偏离，小额罚款。另外两个测试分别检查"新旧相同则为 0"和"随机样本下也非负"，正好是上面两条性质。

---

## 2.5 `grpo_loss`：三板斧合体

最后一块只是把前两块加起来：

```python
def grpo_loss(new_logprobs: torch.Tensor, old_logprobs: torch.Tensor,
              ref_logprobs: torch.Tensor, advantages: torch.Tensor,
              clip_eps: float = 0.2, beta: float = 0.0) -> torch.Tensor:
    """GRPO 总损失 = 裁剪目标损失 + β · KL 惩罚。"""
    return clip_surrogate_loss(new_logprobs, old_logprobs, advantages, clip_eps) \
        + beta * k3_kl(new_logprobs, ref_logprobs)
```

- `clip_surrogate_loss`：往奖励高的方向推，但每步最多走 1±ε（**油门 + 刹车**）；
- `beta * k3_kl`：离参考模型（通常是 SFT 后的模型）越远罚款越重（**锚**）。`beta = 0` 表示不用锚，`beta` 越大管得越严。
- 行尾的反斜杠 `\` 是 Python 的续行符：一行写不下时告诉 Python"下一行还是这条语句"。

注意三个 log 概率的角色分工，别搞混：

| 张量 | 谁算的 | 带梯度？ | 作用 |
|---|---|---|---|
| `new_logprobs` | 当前模型 | **带** | 被优化的对象 |
| `old_logprobs` | 采样时的旧模型 | 不带（`no_grad` 下算的） | 算 ratio，定裁剪基准 |
| `ref_logprobs` | 冻结的参考模型 | 不带 | 算 KL，当锚 |

> 📌 **AI 联系：** 真实的 GRPO 训练（DeepSeek-R1、以及 TRL 等框架里的 `GRPOTrainer`）就是这四个函数的大模型版：用词表几万的大模型采样 $G$ 段完整回答，逐 token 求 log 概率，优势按组归一化，损失 = clip + β·KL。区别只在规模——你本周写的每一行，在真实代码库里都有一一对应的一行。

> 📌 **划重点：** 序列 log 概率 = log_softmax 后按 token 取值再求和；裁剪目标 = $\min(\text{ratio} \cdot A,\ \text{clip}(\text{ratio}) \cdot A)$ 取负；k3 = $e^{\log r} - \log r - 1$，永远非负；总损失 = 裁剪目标 + β·KL。三个 log 概率分清：new 带梯度、old 定基准、ref 当锚。

---

## 动手练习

1. 实现 `llmlab/grpo.py` 里全部 5 个函数（`sequence_logprobs` / `compute_group_advantages` / `clip_surrogate_loss` / `k3_kl` / `grpo_loss`），sync 后跑 `bash scripts/gpu_pytest.sh w18`，9 个测试全绿即毕业。
2. 纸笔题：设 clip_eps = 0.2，优势 $A = -1$，新模型把某回答的概率降为旧的一半（ratio = 0.5）。裁剪前后的目标值各是多少？最终取哪个？（提示：负优势时 clip 的方向感——坏回答的概率也不许一步砍太狠。）
3. 思考题：`k3_kl` 里如果 new 和 ref 只差一点点（$\log r \approx 0$），k3 大约是多少阶的小量？（把 $e^x$ 在 0 附近展开成 $1 + x + x^2/2 + \cdots$ 看看。）

## 参考答案

第 1 题实现见 `reference/grpo.py` 同名函数（卡住 20 分钟再看）。

第 2 题：未裁剪 $0.5 \times (-1) = -0.5$；裁剪后 $0.8 \times (-1) = -0.8$；$\min(-0.5, -0.8) = -0.8$——取裁剪后的。含义：坏消息也只按"最多砍到 0.8 倍"记账，防止一次更新把某类回答的概率打到 0 再也回不来（探索能力会死掉）。

第 3 题：$\text{k3} = e^x - x - 1 \approx \frac{x^2}{2}$——二阶小量。所以小偏离几乎不罚款，大偏离罚款加速上涨，这正是想要的"软绳"手感。

---

零件齐了、测试绿了。但这些静态测试只是"零件质检"——它们拼起来真的能训练吗？下一章上真家伙：逐行走读 `scripts/grpo_toy.py`，看 GRPO 把一个模型从"乱答"训练到"稳答 1+1=2"。

👉 **[第 3 章：动手实战——让模型更会做题](./03-动手实战-让模型更会做题.md)**
