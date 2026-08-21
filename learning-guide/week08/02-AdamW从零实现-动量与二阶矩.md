# 第 2 章：AdamW 从零实现——动量与二阶矩

> 本章你将：
> - 看清朴素 SGD 的"zigzag 病"，然后像发明者一样，一步步给它加上**动量 → 二阶矩 → 偏差修正**，亲手"推导"出 Adam；
> - 一句话说清 AdamW 和 Adam 的区别：weight decay 不掺进梯度，直接收缩参数；
> - 学会 `torch.optim.Optimizer` 的壳：`param_groups`、`state`、`@torch.no_grad()` 各是什么；
> - 读懂 `test_adamw_matches_torch_one_step`——你的实现将和 `torch.optim.AdamW` 对拍到小数点后 6 位。

---

## 2.1 SGD 的 zigzag 病

先回忆 Week 2 的 SGD（随机梯度下降）：每个参数逆着自己的梯度走一小步，$\theta \leftarrow \theta - \text{lr} \cdot g$。简单、有效，但它有一个经典毛病，看下图（真实模拟，不是示意图）：

![SGD / SGD+动量 / Adam 在狭长山谷里的轨迹对比](../../figures/out/w08d2_optimizers.png)

模拟的地形是 $f(x, y) = x^2 + 10y^2$——一个**狭长的山谷**：$y$ 方向陡（斜率 $20y$），$x$ 方向缓（斜率 $2x$）。这种"有的方向陡、有的方向缓"的地形在真实神经网络里是常态。

蓝色是朴素 SGD 的 50 步：它在 $y$ 方向梯度大，于是一大步冲过去——冲过头，被对面的山壁弹回来——再冲过去……**大部分力气花在两岸之间来回震荡（zigzag），真正沿着山谷走向谷底的进步很慢**。把学习率调小能缓解震荡，但 $x$ 方向又会慢如蜗牛。一个 lr，伺候不了两种坡度——这就是 zigzag 病的本质。

> 📌 **呼应 Week 2：** 当时训练 XOR 你就见过它的影子——"换个种子可能卡在平坦区"。那也是同一种病：有些方向几乎没坡度，SGD 的小碎步挪不动。本周就是来治这个病的。

下面我们把药方一味一味地加。

---

## 2.2 第一味药：动量（momentum）——给下降加惯性

zigzag 的观察：**来回震荡的分量方向忽正忽负，而真正指向谷底的分量方向始终一致**。那如果我们不看"当前这一步的梯度"，而是看"最近一串梯度的平均方向"呢？震荡分量会互相抵消，谷底方向会越滚越强——像一个大铁球滚下山：两岸的颠簸动不了它，它只顾着沿山谷加速。

这就是**动量（momentum，一阶矩）**：给每个参数维护一个梯度的"滑动平均" $m$：

$$
m \leftarrow \beta_1 \cdot m + (1 - \beta_1) \cdot g
$$

$\beta_1$ 通常取 0.9，读法是"九成看历史，一成看新梯度"。更新参数时不再用 $g$，而是用 $m$：

$$
\theta \leftarrow \theta - \text{lr} \cdot m
$$

上图中橙色就是 SGD+动量：震荡明显被"熨平"，路线顺多了。这个"九成历史 + 一成新"的加权平均有个正式名字叫**指数移动平均（exponential moving average）**——越老的梯度权重按指数衰减，所以 $m$ 记的是"最近一小段历史"的大方向。

## 2.3 第二味药：二阶矩——给每个参数配自己的步长

动量治了震荡，还没治"一个 lr 伺候不了两种坡度"。再看一眼病因：$y$ 方向梯度天然大（$20y$），$x$ 方向天然小（$2x$）。**如果我们给"梯度一贯很大"的参数自动用小步长、给"梯度一贯很小"的参数自动用大步长**，不就公平了？

记录"梯度一贯有多大"的工具是**二阶矩（second moment）**：梯度平方的滑动平均 $v$：

$$
v \leftarrow \beta_2 \cdot v + (1 - \beta_2) \cdot g^2
$$

（$g^2$ 是逐元素平方；$\beta_2$ 通常取 0.999，比 $\beta_1$ 看得更久远。）你可以把 $\sqrt{v}$ 想成这个参数梯度的**体温计**——"这家伙平时的梯度大概是多大量级"。

更新时，每个参数的步长除以自己的体温计：

$$
\theta \leftarrow \theta - \text{lr} \cdot \frac{m}{\sqrt{v} + \varepsilon}
$$

效果立竿见影：$y$ 方向梯度大 → $v$ 大 → 步长被压小；$x$ 方向梯度小 → $v$ 小 → 步长被放大。**两个方向的"有效步幅"被拉齐了**。$\varepsilon$ 是个极小的数（$10^{-8}$），防止 $v$ 为 0 时除零。上图绿色就是这条完整路线（Adam）：几乎一条直线滑进谷底。

## 2.4 第三味药：偏差修正——头几步别被"从零起步"骗到

慢着，这里藏着一个不易察觉的 bug。$m$ 和 $v$ 的初始值是 0。看第一步：

$$
m_1 = 0.9 \times 0 + 0.1 \times g_1 = 0.1 \, g_1
$$

$m_1$ 只有真实梯度的十分之一！前几步 $m$ 和 $v$ 都**系统性地偏小**——因为它们背着"从零起步"的包袱，还没"热身"到真实量级。不修正的话，头几十步的有效学习率会莫名其妙地小。

修正办法是除以一个"热身进度因子"。可以验证（证明留给有兴趣的读者），跑了 $t$ 步之后，$m$ 平均来说只有真实平均的 $(1 - \beta_1^t)$ 倍，所以除回去：

$$
\hat{m} = \frac{m}{1 - \beta_1^t}, \qquad \hat{v} = \frac{v}{1 - \beta_2^t}
$$

（$\beta_1^t$ 是 $\beta_1$ 的 $t$ 次方。$t$ 越大，$\beta_1^t \to 0$，修正因子 $\to 1$，自动失效——正是我们要的：只修头几步。）

三味药合起来就是 **Adam**（Adaptive Moment estimation，自适应矩估计）：

$$
\theta \leftarrow \theta - \text{lr} \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \varepsilon}
$$

## 2.5 第四味药：解耦 weight decay——Adam 变 AdamW

还差最后一味。**weight decay（权重衰减）** 是一种"防过拟合"的常规手段：每步把参数往 0 的方向轻轻拽一点，$\theta \leftarrow \theta \cdot (1 - \text{lr} \cdot \text{wd})$，防止某些参数长得太大、把训练集背下来。

老 Adam 的做法是把 weight decay **混进梯度**里（$g \leftarrow g + \text{wd} \cdot \theta$），然后一起走 Adam 流程。问题来了：混进去之后，$\text{wd} \cdot \theta$ 这一项也会被体温计 $\sqrt{v}$ 除一下——**梯度大的参数，weight decay 的力度反而被压小**，"防止参数过大"的目的被自己的自适应机制打了折。

**AdamW** 的修复简单粗暴：weight decay 不进梯度，**单独、直接地作用在参数上**，与自适应更新解耦：

$$
\theta \leftarrow \theta \cdot (1 - \text{lr} \cdot \text{wd}) - \text{lr} \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \varepsilon}
$$

一行之差，效果却实打实更好——2017 年那篇论文（Decoupled Weight Decay Regularization）之后，AdamW 几乎全面取代了 Adam，今天训练 LLM 的默认优化器就是它。

> 📌 **划重点：** Adam = SGD + 动量（熨平震荡）+ 二阶矩（每参数自适应步长）+ 偏差修正（修头几步）。AdamW = Adam 的 weight decay 不掺梯度、直接收缩参数。

---

## 2.6 开写：Optimizer 的壳，三个新面孔

我们的 AdamW **继承 `torch.optim.Optimizer`**——借它的"管家骨架"（登记参数、存超参、state_dict 存档），核心 step 逻辑自己写。先认识三个新面孔：

1. **类继承 `class AdamW(torch.optim.Optimizer)`**：我们的类"认领"了 Optimizer 的全部本领，只需实现 `__init__` 和 `step` 两个方法。`super().__init__(params, defaults)` 就是把花名册（params）和默认超参（defaults）交给父类登记。
2. **`param_groups` / `state`**：父类登记完后给你两个字典。
   - `self.param_groups` 是一个列表，每个元素是一组参数 + 它们的超参：`group["params"]` 是参数列表，`group["lr"]`、`group["betas"]`、`group["eps"]`、`group["weight_decay"]` 是这组参数用的超参。分"组"是为了让不同参数可以用不同 lr（我们只用一组）；
   - `self.state` 是"每个参数的私人储物柜"，用参数本身当钥匙：`self.state[p]` 是参数 `p` 的字典，我们在里面存它的 $t$、$m$、$v$。
3. **`@torch.no_grad()`**：写在 `def step` 头上的**装饰器（decorator）**——一句话解释：它是"给函数套一层包装"的语法，这个包装的效果是**函数体里所有 torch 运算都不记账**（不搭计算图、不求梯度）。更新参数是纯数值操作，绝不能被 autograd 盯上，否则反向图会越缠越乱。

骨架（`llmlab/training.py` 已给定 `__init__`，你要填的是 `step`）：

```python
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas: tuple = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        raise NotImplementedError("TODO: Week 8 —— AdamW 一步更新")
```

`closure` 参数是 torch 优化器的接口约定（某些优化算法需要"重复算 loss"的回调），我们永远不用，但签名必须有——测试和 `torch.optim` 的工具都按这个签名调用。

## 2.7 step 逐行讲（参考答案）

```python
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"] += 1
                t = state["t"]
                m, v = state["m"], state["v"]
                m.mul_(beta1).add_(g, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                # AdamW：weight decay 直接作用在参数上，与自适应梯度解耦
                p.mul_(1 - lr * wd)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss
```

**开头三行**：`closure` 的礼节性处理。如果调用者传了 closure，就在 `torch.enable_grad()` 里执行它算 loss——`enable_grad` 是 `no_grad` 的反向开关，"临时恢复记账"。我们用不上，但保留它让接口和官方优化器完全兼容。

**外层循环**：遍历参数组，把这组的四个超参读出来。`beta1, beta2 = group["betas"]` 是 Python 的"解包"——元组 `(0.9, 0.999)` 的两个元素分别赋给两个变量。

**内层循环，每个参数六件事**：

1. **`if p.grad is None: continue`**——这个参数这一步没收到梯度（比如没参与本次前向），跳过它。这是健壮性必备：没有 `.grad` 还去更新会报错。
2. **开储物柜**：`self.state[p]` 第一次见是空字典（`len(state) == 0`），就初始化三样东西：步数 `t = 0`，以及和参数同形状的全零 `m`、`v`（`torch.zeros_like(p)` = "造一个和 p 同形状同 dtype 的全零张量"）。
3. **步数加一**：`state["t"] += 1`。注意 t 从 1 开始计——偏差修正里的 $t$ 是"这是第几步"，第 1 步就该除以 $1 - \beta_1^1$。
4. **更新两个滑动平均**（注意函数名末尾的下划线 `_`，Week 1 的约定：**就地修改**，直接改 m/v 自己，不产生新张量）：
   - `m.mul_(beta1).add_(g, alpha=1 - beta1)`：$m \leftarrow \beta_1 m$，再 $m \leftarrow m + (1-\beta_1) g$。`add_` 的 `alpha` 参数是"加数的倍数"；
   - `v.mul_(beta2).addcmul_(g, g, value=1 - beta2)`：`addcmul_(g, g)` 是"加上 $g \times g$（逐元素乘）"，`value` 是倍数——合起来 $v \leftarrow \beta_2 v + (1-\beta_2) g^2$。
5. **偏差修正**：`m_hat = m / (1 - beta1 ** t)`。Python 里 `**` 是乘方，`beta1 ** t` 就是 $\beta_1^t$。这里故意**不用**就地操作——`m_hat` 是新张量，`m` 本身要保持"未修正"的样子存回储物柜，供下一步继续滚动。
6. **更新参数**（两行就是 2.5 节的公式）：
   - `p.mul_(1 - lr * wd)`：weight decay，直接收缩参数；
   - `p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)`：`addcdiv_(a, b, value=c)` 是"$p \leftarrow p + c \cdot (a / b)$（逐元素除）"——代进去就是 $p \leftarrow p - \text{lr} \cdot \hat{m} / (\sqrt{\hat{v}} + \varepsilon)$。

**最后 `return loss`**：没用 closure 时返回 `None`，和官方优化器行为一致。

> ⚠️ **易踩坑：** 更新 $m$、$v$、$p$ 必须用**就地操作**（带下划线的 `mul_`/`add_`/`addcdiv_`），不能写 `m = beta1 * m + ...`。原因：储物柜 `state["m"]` 存的是那个张量对象，就地改才改的是柜子里的东西；如果赋一个新张量给局部变量 `m`，柜子里的旧张量原封不动，下一步读出来还是老的——优化器会"失忆"。参数 `p` 同理：模型里登记的是这个对象，必须就地改。

---

## 2.8 测试讲读：和官方对拍

`test_adamw_matches_torch_one_step` 是本周最爽的测试——它把你的实现和 `torch.optim.AdamW` 摆在一起，走**同一步**，比到小数点后 6 位：

```python
def test_adamw_matches_torch_one_step(mod):
    tr = mod("training")
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(4, 4))      # 给你的优化器
    p2 = torch.nn.Parameter(p1.data.clone())        # 给官方的，初始值一模一样
    grad = torch.randn(4, 4)
    p1.grad = grad.clone()
    p2.grad = grad.clone()                          # 梯度也一模一样
    mine = tr.AdamW([p1], lr=0.01, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)
    theirs = torch.optim.AdamW([p2], lr=0.01, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)
    mine.step()
    theirs.step()
    assert torch.allclose(p1.data, p2.data, atol=1e-6)
```

读测试学三个细节：

- **`torch.nn.Parameter`**：就是"会被当作模型参数的张量"（Week 5 见过）——优化器的花名册里登记的都是它；
- **`p.grad = grad.clone()`**：跳过 forward/backward，手动把梯度塞进 `.grad`——这样两个优化器面对的输入**逐位相同**，对拍才有意义；
- **为什么只拍一步？** 因为一步就足以检验全部公式：$t=1$ 时的偏差修正（$1-\beta_1^1$ 最容易写错成 $1-\beta_1$ 或漏掉）、weight decay 的顺序、`addcdiv_` 的符号，任何一个错，$10^{-6}$ 的精度下都藏不住。一步拍平，步步都对——公式是同一套，迭代只是重复。

另一个测试 `test_adamw_quadratic_bowl` 则是**行为验证**：最小化 $f(x) = (x - c)^2$（谷底在 $c$），用你的 AdamW 跑 500 步，断言参数收敛到 $c$ 附近。对拍保证"公式对"，收敛保证"真的能用"——两种测试风格（Week 2 说过：测行为 vs 测数值）这里都齐了。

> 📌 **AI 联系：** 今天全世界的 LLM 预训练，优化器一栏几乎清一色写着 AdamW（betas 常用 (0.9, 0.95)，weight decay 0.1）。你本章写的 20 行代码，和驱动千亿参数模型的优化器在算法上**一模一样**——区别只在工程（分布式、混合精度，Week 10、13 见）。

---

## 动手练习

1. 实现 `llmlab/training.py` 里 `AdamW.step`，sync 后跑 `bash scripts/gpu_pytest.sh w08`，确认 `test_adamw_quadratic_bowl` 和 `test_adamw_matches_torch_one_step` 两个测试变绿。
2. 思考题：偏差修正里，第 1 步的 $m$ 会被除以 $1 - 0.9^1 = 0.1$，第 100 步除以 $1 - 0.9^{100}$。算出第 100 步的除数大约是多少，并回答：为什么偏差修正"只修头几步，之后自动失效"？
3. 思考题：如果把 `p.mul_(1 - lr * wd)` 放到 `p.addcdiv_(...)` **之后**写，一步之后参数会和原来差多少？（提示：顺序影响的是"weight decay 收缩的是旧参数还是新参数"，把两行展开成代数式对比一下。这个差别极小但存在——这也是为什么对拍测试要求顺序和官方一致。）

## 参考答案

第 1 题实现见 `reference/training.py` 的 `AdamW`（卡住 20 分钟再看）。

第 2 题：$0.9^{100} \approx 2.66 \times 10^{-5}$，除数 $\approx 0.99997 \approx 1$。$t$ 越大 $\beta_1^t$ 指数级衰减到 0，修正因子 $\to 1$——头几步 $m$ 背着"从零起步"的包袱需要放大，几十步之后包袱没了，修正自动退场。

第 3 题：设自适应更新量为 $u = \text{lr} \cdot \hat{m} / (\sqrt{\hat{v}} + \varepsilon)$。先 decay 后更新得 $p' = p(1 - \text{lr}\,\text{wd}) - u$；先更新后 decay 得 $p'' = (p - u)(1 - \text{lr}\,\text{wd}) = p(1-\text{lr}\,\text{wd}) - u + \text{lr}\,\text{wd}\cdot u$。差值 $\text{lr}\,\text{wd}\cdot u$ 是三个小量的乘积，极小但不为零——和官方实现对拍 6 位小数时足以露馅。

---

优化器有了。但还有一个问题没解决：**学习率全程一样大真的好吗？** 开头参数是乱的、结尾要精修——下一章给学习率画一条"先热身、再降温"的曲线，外加一根防爆炸的保险丝。

👉 **[第 3 章：学习率曲线与梯度裁剪](./03-学习率曲线与梯度裁剪.md)**
