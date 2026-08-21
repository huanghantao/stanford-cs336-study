# 第 4 章：SwiGLU——带门的前馈网络

> 本章你将：
> - 说清楚前馈网络（FFN）在 Transformer 里干嘛：注意力负责"交流"，FFN 负责每个位置的"独立思考"；
> - 认识 SiLU 激活函数：$x \cdot \text{sigmoid}(x)$，ReLU 的平滑版；
> - 建立 SwiGLU 的门控直觉：w1 是门、w3 是内容、w2 投回原维度；
> - 知道 $d_{ff} \approx \frac{8}{3} d_{model}$ 且取 64 的倍数这句话的来历；
> - 亲手实现 `silu` 和 `SwiGLU`，本周 7 个测试全部跑绿。

---

## 4.1 动机：每个位置的"独立思考"

Week 7 你会看到一个 TransformerBlock 由两半组成：**注意力**（下周造）和**前馈网络（feed-forward network，FFN）**（本章造）。分工一句话：

- 注意力：让各个 token 之间**交流**——"我这个词该听谁的"；
- FFN：每个 token 拿着交流回来的信息，**各自独立地加工**——同一台机器，逐位置过一遍，互不干扰。

FFN 的"独立"很彻底：输入 `(32, 128, 512)`（32 段 × 128 个 token × 512 维），FFN 眼里就是 4096 个互不相干的 512 维向量，每个都经历同样的变换。Week 2 的两层网络你已经见过 FFN 的雏形：**升维 → 非线性 → 降维**。先升到更宽的 $d_{ff}$ 维（"展开来想"），过一个非线性激活（"拐弯"，没有它多少层都等价于一层），再投回 $d_{model}$ 维。

本章的 SwiGLU 是这个套路的"现代加强版"：加一扇**门**。

> 📌 **AI 联系：** 数参数的时候你会惊讶：一个 TransformerBlock 里约 **2/3 的参数在 FFN 里**（第 1 章的三个大矩阵），注意力反而占小头。可以说 FFN 是模型"知识仓库"的主体——注意力决定怎么查，FFN 里存着查什么。

---

## 4.2 先造小零件：SiLU 激活函数

**激活函数（activation）**是网络里的"拐弯"：一个逐元素的非线性函数。Week 2 你用过 ReLU（$\text{ReLU}(x) = \max(0, x)$，负数砍掉、正数放行）。SiLU 是它的平滑升级版：

$$
\text{SiLU}(x) = x \cdot \text{sigmoid}(x)
$$

其中 $\text{sigmoid}(x) = \dfrac{1}{1 + e^{-x}}$，那条熟悉的 S 形曲线：把任何数压到 $(0, 1)$ 区间——$x$ 很大时 ≈ 1，$x$ 很小时 ≈ 0，$x = 0$ 时正好 0.5。

所以 SiLU 就是"**x 乘上一个 0 到 1 之间的开关**"：

- $x = 10$：sigmoid ≈ 1，SiLU ≈ 10（**大正数 ≈ 原样放行**）；
- $x = -10$：sigmoid ≈ 0，SiLU ≈ 0（**大负数 ≈ 关到零**）；
- $x = 1$：sigmoid ≈ 0.731，SiLU ≈ 0.731（中间地带平滑过渡）。

和 ReLU 对比：ReLU 在 0 点有个生硬的折角，负数区域一刀切死；SiLU 处处平滑，负数区域有一条"小尾巴"（不完全归零）。平滑的好处是梯度处处存在且变化柔和，深层网络更好训——这就是主流模型从 ReLU 系换到 SiLU 系的原因。

测试手算值备查：$\text{SiLU}(1) = 1 \times 0.7311 \approx 0.7311$。

---

## 4.3 SwiGLU：给 FFN 装一扇门

朴素的 FFN 是 $\text{w2}(\text{激活}(\text{w1}(x)))$，两个矩阵。SwiGLU 的思路：**信息不该无差别放行，该有个"门"挑着放**。于是加第三个矩阵，兵分两路：

$$
\text{SwiGLU}(x) = \text{w2}\big(\ \text{SiLU}(\text{w1}(x)) \odot \text{w3}(x)\ \big)
$$

![SwiGLU 前馈网络：两路分支，逐元素门控](../../figures/out/w05d1_swiglu.png)

对照上图走一遍数据流（x 的形状 `(..., d_model)`）：

1. **上分路（门）**：$\text{w1}(x)$ 升到 $d_{ff}$ 维，过 SiLU——输出落在"0 附近到正数"之间，扮演"放多少过去"的**开关系数**；
2. **下分路（内容）**：$\text{w3}(x)$ 同样升到 $d_{ff}$ 维，不做激活——这是要传下去的**信息本体**；
3. **逐元素相乘**（$\odot$，代码里的 `*`）：门 × 内容。门的每一维独立决定"内容对应维放几成过去"——这就是**门控（gating）**；
4. **w2 投回**：把过了门的 $d_{ff}$ 维信息压缩回 $d_{model}$ 维，交给下一层。

为什么要有门？直觉版：升维到 $d_{ff}$ 后，每一维可以想成一个"候选特征"（比如"主语是复数吗""在聊编程吗"）。门控让网络学会**按输入动态筛选**——这个输入来了，第 37 号特征全开、第 102 号特征全关——而不是所有特征一视同仁。实验上（CS336 会引用的那批论文），带门的 FFN 在同等参数量下稳定优于朴素 FFN，于是 Llama 这一代模型全部标配 SwiGLU。

> 💡 **你可能会问：$d_{ff}$ 到底取多少？**
>
> 经典 FFN（两矩阵版）取 $d_{ff} = 4\,d_{model}$。SwiGLU 多一个矩阵，为了不涨参数量，把 $d_{ff}$ 缩到 $\frac{8}{3}\,d_{model} \approx 2.67\,d_{model}$——三个 $\frac{8}{3}$ 维的矩阵 ≈ 两个 4 维的矩阵，参数预算持平。再取个 64 的倍数（GPU 喜欢整齐的维度，Week 10 讲为什么）。例：$d_{model} = 768$ 时 $\frac{8}{3} \times 768 = 2048$，恰好是 64 的倍数。

---

## 4.4 写代码：`silu` 和 `SwiGLU`

参考答案（`reference/modules.py`）。先是小函数：

```python
def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU 激活：x * sigmoid(x)。"""
    return x * torch.sigmoid(x)
```

一行。`*` 是逐元素乘（Week 1 的老坑：`@` 才是矩阵乘），`torch.sigmoid` 逐元素算 S 曲线。不是 `nn.Module`，因为它没有参数——纯函数。

然后是本周的集大成者：

```python
class SwiGLU(nn.Module):
    """SwiGLU 前馈网络：w2( silu(w1(x)) * w3(x) )。

    三个 Linear 都不带 bias；d_ff 通常取 8/3·d_model 附近的 64 的倍数。
    直觉：w1 是"门"（决定放多少过去），w3 是"内容"，w2 把通过门的内容投回 d_model。
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))
```

逐行讲：

1. **`__init__` 里的三个 `Linear`**：用的就是第 1 章你写的 `Linear`（同一个文件，直接用）。w1/w3 是 $d_{model} \to d_{ff}$（升维），w2 是 $d_{ff} \to d_{model}$（投回）。**注意：Module 里套 Module 完全合法**——`nn.Module` 的参数登记是递归的，w1/w2/w3 的 weight 会自动被外层 SwiGLU 收集，优化器一个都不会漏。
2. **`forward` 一行**：从内往外读——`self.w1(x)`（门路升维）→ `silu(...)`（变开关系数）→ `* self.w3(x)`（乘上内容，逐元素门控）→ `self.w2(...)`（投回 $d_{model}$）。和 4.3 节的公式逐项对应。

跑测试，本周收官：

```bash
make sync
bash scripts/gpu_pytest.sh w05
```

最后两个测试：

- `test_silu`：验证 $\text{SiLU}(0) = 0$、$\text{SiLU}(10) \approx 10$、$\text{SiLU}(-10) \approx 0$、$\text{SiLU}(1) \approx 0.7311$；
- `test_swiglu_forward`：$d_{model} = 2$、$d_{ff} = 3$，三个矩阵全填 1，$x = [1, 1]$，手算 $\text{w1}(x) = [2,2,2]$ → SiLU ≈ $1.7616$ → 乘内容 $[2,2,2]$ ≈ $3.5232$ → w2 求和 ≈ $10.5697$。和你代码的输出对拍。

**7 个测试全绿了，本周收工！** 回头看一眼你写的东西：Linear、Embedding、RMSNorm、silu、SwiGLU——这不是练习册上的玩具，是 Llama 源代码里逐行同构的部件。

> ⚠️ **易踩坑：** `silu(self.w1(x)) * self.w3(x)` 里两路都是 `(..., d_ff)`，逐元素乘没问题；但如果你手滑写成 `silu(self.w1(x)) @ self.w3(x)`（逐元素乘写成矩阵乘），`(batch, d_ff) @ (batch, d_ff)` 形状直接爆炸（或在你没察觉时算出奇怪的东西）。记住口诀：**门控是 `*`，变换是 `@`**。

> 📌 **划重点：** FFN = 每个位置独立的"升维 → 非线性 → 降维"。SwiGLU 给它装门：$\text{w2}(\text{SiLU}(\text{w1}(x)) \odot \text{w3}(x))$——w1 定开关、w3 供内容、w2 投回。$d_{ff} \approx \frac{8}{3} d_{model}$ 取 64 的倍数，参数预算和经典版持平。

---

## 动手练习

1. 实现 `llmlab/modules.py` 里的 `silu` 和 `SwiGLU`，sync 后跑 `bash scripts/gpu_pytest.sh w05`，确认本周 7 个测试**全部绿**。
2. 纸笔题：$d_{model} = 512$ 的 SwiGLU，按 $\frac{8}{3} d_{model}$ 取 $d_{ff}$（要求 64 的倍数），$d_{ff}$ 取多少？三个矩阵一共多少个参数？（不算 bias。）
3. 思考题：如果把 SwiGLU 的下分路也加上 SiLU（$\text{SiLU}(\text{w1}(x)) \odot \text{SiLU}(\text{w3}(x))$），内容路会发生什么？为什么原始设计不给内容路加激活？
4. 挑战题：测试里三个矩阵全填 1 时，$\text{w1}(x) = [2, 2, 2]$ 是怎么来的？用第 1 章的"行 = 配方"读法解释 w2 为什么最后是"求和"。

## 参考答案

第 1 题实现见 `reference/modules.py` 的 `silu` 和 `SwiGLU`（卡住 20 分钟再看）。

第 2 题：$\frac{8}{3} \times 512 \approx 1365.3$，往上取 64 的倍数得 $d_{ff} = 1408$（$1408 = 64 \times 22$；向下取 1344 也说得通，实际工程取接近者）。参数：三个 $512 \times 1408$ 矩阵，共 $3 \times 512 \times 1408 = 2{,}162{,}688$ 个，约 216 万。

第 3 题：SiLU 会把内容路的负值也压到 0 附近——内容里的"负信息"被门外的第二道筛子误杀。原始设计让内容路保持**线性**（不加激活），信息量无损，筛选只交给门路一个，分工干净。

第 4 题：w1 全 1 意味着每行配方都是"把所有输入分量加起来"，$x = [1, 1]$ 所以每个输出特征都是 $1 + 1 = 2$。w2 全 1 同理：每行配方是"把 $d_{ff}$ 维全加起来"，所以输出是 $1.7616 \times 2 \times 3$……准确说是 $3.5232 \times 3 \approx 10.5697$——全 1 矩阵把"加权混合"退化成"纯求和"，这就是测试选手算它的原因。

---

> 零件去向预告：SwiGLU 下下周（W7）**整装进每个 TransformerBlock**——注意力（W6 造）在前、SwiGLU 在后，中间各垫一个 RMSNorm（W5 第 3 章造），这就是 Llama 式 Block 的完整食谱。本周四个零件届时全部上岗，一个都不剩。

至此，Week 5 的四个零件全部造完：**Linear（变换）、Embedding（查表）、RMSNorm（尺子）、SwiGLU（思考）**。下周进军 Transformer 的灵魂——注意力机制：softmax 怎么数值稳定、QKᵀ 为什么要除以 $\sqrt{d}$、怎么不让模型偷看未来、位置怎么编码。

👉 **[Week 6：Transformer 部件（下）——注意力与位置编码](../week06/README.md)**
