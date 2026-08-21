# 第 4 章：动手实战——XOR 与批次训练

> 本章你将：
> - 写下最后四个函数：`make_xor` / `predict` / `accuracy` / `iterate_batches`；
> - 亲眼见证：3000 步训练后，loss 从 0.79 跳水到 $10^{-14}$，XOR 四类全分对；
> - 上一堂"局部最优"启蒙课：**同一个网络，换个随机种子可能就卡死在平坦区**；
> - 学会 `iterate_batches`——DataLoader 的"手动挡"，顺便搞懂 Python 的 `yield`（生成器）。

---

## 4.1 XOR：神经网络史上的名场面

**XOR（异或）** 是这样一个函数：两个输入**不同**输出 1，**相同**输出 0。四个样本就是全部数据：

| $x_1$ | $x_2$ | 标签 $y$ |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

它是机器学习史上的名场面：1969 年有人证明了**单层**感知机（没有隐藏层）永远学不会 XOR，直接导致了神经网络的第一次寒冬——因为 XOR 线性不可分（第 1 章说过，画不出一条直线分开两类）。而解法就是你本周写的东西：**加一个带激活函数的隐藏层**。所以这一章不只是练手，是给 50 年前的争论一个交代。

`make_xor` 把这张表造成两个张量（参考答案）：

```python
def make_xor() -> tuple[torch.Tensor, torch.Tensor]:
    """XOR 数据集：4 个样本，标签是异或（接 matrix-intuition Week 8 的大结业）。"""
    X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([[0.], [1.], [1.], [0.]])
    return X, y
```

形状读一遍：X 是 `(4, 2)`——4 个样本、每个 2 维；y 是 `(4, 1)`——每行一个标签。注意 `0.` 带小数点：造出来是 float32（神经网络的粮食），不是整数。返回值标注 `tuple[...]` 表示"返回一个二元组"，调用处 `X, y = make_xor()` 一行拆包。

---

## 4.2 推理模式：`predict` 和 `torch.no_grad()`

训练完了要用网络做预测。预测时有个讲究：**只求值，不求导**——不需要记账、不需要搭计算图，省内存省时间。写法是包一层"免记账罩子"：

```python
def predict(net: nn.Module, X: torch.Tensor) -> torch.Tensor:
    """推理模式前向（不记录梯度）。"""
    with torch.no_grad():
        return net(X)
```

`with ... :` 是 Python 的**上下文管理器**：进入缩进块时"罩子生效"，离开时自动恢复原状。`torch.no_grad()` 这个罩子里，所有运算都不记账——出来的张量 `requires_grad` 是 False，反向传播无从谈起。测试 `test_predict_no_grad` 检查的就是这个：

```python
out = fn.predict(net, X)
assert out.requires_grad is False     # 罩子里出来的，不带追踪器
assert out.shape == (3, 1)
```

> ⚠️ **易踩坑：** 忘了包 `no_grad` 也不会报错——但每预测一次就白白搭一张计算图，内存越吃越多。真实项目里"验证集上内存爆炸"十有八九是这个。**训练用 net(X)，评估用 predict(net, X)**，分清场合。

`accuracy` 顺手把"预测有多准"量化（参考答案）：

```python
def accuracy(net: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """二分类准确率：预测值四舍五入到 0/1 后与目标比较。"""
    pred = (predict(net, X) > 0.5).float()
    return (pred == y).float().mean().item()
```

逐零件：网络输出是 0~1 附近的实数，`> 0.5` 变成布尔张量（True/False）；`.float()` 把 True→1.0、False→0.0（布尔不能直接算平均，先转成数）；`pred == y` 逐元素比对，又对出一张布尔表；再 `.float().mean()`——True 当 1 算，平均值就是"对的比例"；最后 `.item()` 抠成 Python float。一行总结：**预测四舍五入，和目标比对，算对的比例**。

---

## 4.3 见证时刻：3000 步，loss 跳水

万事俱备，把第 3 章的 `train` 跑起来（测试 `test_train_xor` 干的就是这件事）：

```python
torch.manual_seed(2)                          # 定种子（本节后面讲为什么偏偏是 2）
net = fn.TwoLayerNet(2, 8, 1)
X, y = fn.make_xor()
losses = fn.train(net, X, y, lr=0.5, steps=3000)
# 验收：len(losses) == 3000、losses[-1] < 0.05、accuracy == 1.0
```

真实的 loss 曲线长这样（这是仓库里实际跑出来的图，不是示意图）：

![XOR 训练 loss 曲线](../../figures/out/w02d3_loss_curve.png)

读图三要点：

1. **起点 loss ≈ 0.79**：随机初始化的网络输出和乱猜差不多，MSE 自然大；
2. **前几百步垂直跳水**：y 轴是对数刻度（每格差 100 倍），这条近乎垂直的线意味着 loss 从 $10^{-1}$ 量级一路砸到 $10^{-13}$ 量级——**梯度下降真的在干活**；
3. **终点 loss ≈ 3.55e-14**：基本就是 0，剩下的是浮点数精度极限。`accuracy` 此时是 1.0：四类全对。

再看网络"脑子里的地图"——**决策边界**（同样是真实训练结果）：在平面上每个点都让网络预测一次，颜色表示预测偏向哪一类：

![XOR：两层网络学到的决策边界](../../figures/out/w02d2_xor.png)

两个蓝色圆点（类别 0）和两个橙色方块（类别 1）被三条弯出来的分界线隔得清清楚楚。第 1 章说的"加个隐藏层就能拐弯"，这就是拐弯的样子——**单层网络只能画一条直线，两层网络画出了折线围成的区域**。

跑测试验收你的实现：

```bash
make sync
bash scripts/gpu_pytest.sh w02
```

期待：`test_mse_loss`、`test_net_shapes`、`test_train_step_decreases_loss`、`test_train_xor`、`test_predict_no_grad` 全绿。

---

## 4.4 教学点：换个种子，可能就卡住了

上面的漂亮结果有一个前提——`torch.manual_seed(2)`。测试注释里写得很坦白：

```python
# 固定种子=2：XOR 有平坦区，某些初始化会卡住（教程里会把这当作"局部最优"的教学点）。
# 用本课程规定的 TwoLayerNet(2, 8, 1) + 这个种子，能稳定收敛到 0。
```

**为什么种子会影响结果？** 链条是这样的：种子 → 决定随机初始权重 → 决定你在"损失山地"（第 2 章）上的**出发点**。XOR 的损失地形不友好：某些区域是一望无际的**平地（平坦区）**——梯度约等于 0，逆梯度走等于原地踏步。从好位置出发（种子 2），3000 步一路冲到谷底；从倒霉位置出发，蒙眼走进平地，走 3000 步 loss 还在 0.25 附近躺平（四个样本猜成"全是 0.5"），准确率 50%——和瞎猜一样。

你可以（在 Mac 上本地）做个实验：把种子换成 0、1、3、5……各训一次，看哪些收敛哪些卡住。这就是你和大模型训练的第一次"现实碰撞"：

> 📌 **AI 联系：** "初始化运气不好就训练失败"是深度学习的日常。工程上的对策主要有三：换更好的初始化（Week 5 的截断正态初始化）、换更聪明的优化器（Week 8 的 AdamW，动量能帮你"滚过"小平地）、以及最朴素的——**多换几个种子重跑**。Week 8 第 2 章你会亲手实现 AdamW，到时候记得回来看看它怎么对付这块平地。

> 📌 **划重点：** 训练结果依赖随机初始化（种子）；XOR 有平坦区，倒霉的初始化会卡住——这就是局部最优/鞍点的玩具版。测试用 seed=2 不是作弊，是课程设计好的"稳定能收敛"的起点。

---

## 4.5 `iterate_batches`：手动挡 DataLoader

XOR 只有 4 个样本，一次全算（全批量）没问题。但真实数据有几十亿条——内存放不下、一次梯度也算不动。真实训练的做法：**每次随机抽一小批（batch）算梯度**。`iterate_batches` 就是这个"分批器"的手动挡版本（PyTorch 官方零件叫 DataLoader，原理一模一样）：

```python
def iterate_batches(X: torch.Tensor, y: torch.Tensor, batch_size: int,
                    shuffle: bool = True, seed: int = 0):
    """把数据切成一批一批（生成器）：每次 yield (X_batch, y_batch)。"""
    n = X.shape[0]
    idx = torch.arange(n)
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        idx = idx[torch.randperm(n, generator=g)]
    for start in range(0, n, batch_size):
        batch_idx = idx[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]
```

**先讲最大的新面孔：`yield` 和生成器（generator）。**
普通函数用 `return`：一次算完所有结果，打包返回，函数结束。带 `yield` 的函数不一样——它变成一个**生成器**：调用时不真正执行，而是在 `for` 循环里**每次要数据时才往下跑到下一个 yield**，交出一批，暂停，下次接着跑。类比：`return` 是一次性上齐所有菜，`yield` 是"吃完一盘上下一盘"。好处：100 万个样本不用先切成 25 万批存在内存里，要一批切一批。

用法长这样：

```python
for X_batch, y_batch in iterate_batches(X, y, batch_size=4):
    # 对这个小批做五部曲
    ...
```

**再逐行讲实现：**

1. `n = X.shape[0]`：样本总数（第 0 维）。
2. `idx = torch.arange(n)`：造下标 `[0, 1, 2, ..., n-1]`——`arange` 就是 torch 版的 `range`，但产出张量。**先切下标、再用下标取数据**，是保证 X 和 y"同步打乱"的关键。
3. `shuffle=True` 时：`torch.Generator().manual_seed(seed)` 造一个独立的随机数发生器（不污染全局种子）；`torch.randperm(n, generator=g)` 给出"0 到 n-1 的随机排列"（random permutation）；`idx[...]` 用这个排列重排下标。
4. `range(0, n, batch_size)`：起点序列 0, batch_size, 2×batch_size, ...
5. `idx[start:start + batch_size]`：切片取这一段的下标。**最后一批不足 batch_size 也照常 yield**（切片超界自动截断，不会报错）。
6. `X[batch_idx]`：**用下标张量取行**——`X[[3, 0, 2]]` 就是按 3、0、2 的顺序取三行。这个"花式索引"本周第一次见，以后天天用。

测试检查两件事：

- `test_iterate_batches_cover_all`：10 个样本、batch_size=4、不打乱 → 批次大小是 `[4, 4, 2]`，且拼起来**覆盖全部样本、不重不漏**；
- `test_iterate_batches_shuffle_deterministic`：同一个 seed 跑两次，打乱的顺序**一模一样**（可复现），且打乱后仍包含全部样本。

> 💡 **你可能会问：为什么训练时要打乱（shuffle）？**
>
> 如果数据有顺序规律（比如前一半是猫、后一半是狗），按顺序分批，网络每批只见一个极端，梯度方向来回猛摆。打乱后每批都是"均匀抽样"，梯度稳定得多。这也是 SGD 里"随机（stochastic）"的正式含义——第 2 章埋的伏笔在此揭晓。

> ⚠️ **易踩坑：** 打乱时千万别 X 和 y 各打乱各的——那样第 3 个输入就配上了第 7 个标签，数据全乱。正确姿势就是上面的：**只打乱一份下标，X 和 y 用同一份下标取**。

---

## 4.6 全绿时刻

```bash
make sync
bash scripts/gpu_pytest.sh w02
```

7 个测试应全绿：`test_mse_loss`、`test_net_shapes`、`test_train_step_decreases_loss`、`test_train_xor`、`test_predict_no_grad`、`test_iterate_batches_cover_all`、`test_iterate_batches_shuffle_deterministic`。

| 报错/红灯 | 大概率原因 | 去哪复习 |
|---|---|---|
| `test_net_shapes` 参数数不对 | `nn.Linear` 参数顺序写反（先 d_in 后 d_out） | 第 1 章 1.3 节 |
| `test_train_step_decreases_loss` 红 | 五部曲顺序错 / 忘了 backward / lr 传错 | 第 3 章 |
| `test_train_xor` 红 | `train` 里忘了定种子之外的随机性？不——检查 `accuracy` 的 `> 0.5` 和 `.float()` | 本章 4.2 节 |
| `test_predict_no_grad` 红 | `predict` 忘了包 `torch.no_grad()` | 本章 4.2 节 |
| 批次测试红 | 最后一批截断逻辑 / shuffle 用了全局随机而非独立 Generator | 本章 4.5 节 |

---

## 动手练习

1. 实现 `llmlab/first_net.py` 的 `make_xor`、`predict`、`accuracy`、`iterate_batches`，sync 后跑 `bash scripts/gpu_pytest.sh w02`，7 个测试全绿，本周通关。
2. 思考题：`iterate_batches(X, y, batch_size=3)` 用在 4 个 XOR 样本上，会产出几批？每批几个？如果把这样的小批训练套进五部曲（每批一次 train_step），和现在的"全批量"训练比，梯度的"噪声"会变大还是变小？
3. 思考题（连 Week 1）：`accuracy` 里 `(predict(net, X) > 0.5)` 生成的布尔张量做 `.float()` 再 `.mean()`。如果漏掉 `.float()` 直接对布尔张量 `.mean()` 会发生什么？为什么？

## 参考答案

第 1 题实现见 `reference/first_net.py` 同名函数（卡住 20 分钟再看）。

第 2 题：产出两批：3 个 + 1 个（最后一批不足也照常 yield）。小批训练的梯度只基于 3 个样本，和全量 4 个样本的"真梯度"有偏差——批越小噪声越大。但噪声不全是坏事：它有时能把你"震"出平坦区（和 4.4 节呼应）。批大小的权衡 Week 8/Week 14 还会回来聊。

第 3 题：布尔张量直接 `.mean()` 会报 dtype 错误（PyTorch 不允许对 bool 求平均）。必须 `.float()` 转成 1.0/0.0 才能算平均值——"True 当 1 算"这个约定全靠这一步转换。

---

恭喜，你的第一个神经网络毕业了。最后一章不写代码，抬头看路：为什么说这条五部曲循环"就是一切"。

👉 **[第 5 章：AI 联系——这条训练循环就是一切](./05-AI联系-这条训练循环就是一切.md)**
