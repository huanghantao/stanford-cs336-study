# 第 1 章：环境搭建——Mac 写代码，GPU 跑测试

> 本章你将：
> - 搞懂 `ssh gpu` 是什么：你的 Mac 怎么连上远处的 GPU 服务器；
> - 逐行看懂两个脚本：`sync_to_gpu.sh`（同步代码）和 `gpu_pytest.sh`（远程跑测试）；
> - 理解 `IMPL` 环境变量机制：同一套测试，怎么一会儿考你、一会儿考参考答案；
> - 先跑 `IMPL=reference` 见证 13 个测试全绿（终点长这样），再跑默认看你的战场全红（起点长这样）。

---

## 1.1 为什么不能在 Mac 上直接跑？

你的 Mac 很强，但它没有 NVIDIA GPU。这门课从 Week 10 开始要写直接跑在 GPU 上的程序（Triton kernel、FlashAttention），训练模型更是非 GPU 不可。所以我们的分工是：

| 角色 | 干什么 |
|---|---|
| **Mac（你面前的机器）** | 写代码、读教程、改文档——编辑器的家 |
| **GPU 服务器（远处的机器）** | 跑测试、跑训练——干重活的家 |

这意味着每次改完代码，都要做两件事：**把代码送上服务器**，然后**在服务器上跑测试**。这两件事各有一个脚本替你干，本章就是把它们拆开看明白。

> 💡 **你可能会问：为什么不直接在服务器上写代码？**
>
> 可以，但体验差：远程编辑卡顿、编辑器插件不全。本地写 + 一键同步是业界最常见的远程开发模式之一，顺便你还能学会 rsync 和 ssh 这两个伴你一生的工具。

---

## 1.2 `ssh gpu` 是什么

在你的 Mac 终端里输入：

```bash
ssh gpu
```

如果一切正常，你会发现提示符变了——你已经"坐在"GPU 服务器的终端前了。`ssh`（secure shell）是"远程登录另一台电脑的终端"的标准工具。

那 `gpu` 是什么？它不是一台机器的真实名字，而是一个**别名**，定义在 Mac 的 `~/.ssh/config` 文件里（`~` 表示你的用户主目录）。打开它你会看到类似这样的内容：

```text
Host gpu
    HostName 123.45.67.89      # 服务器的真实 IP
    User root                  # 登录用户名
    IdentityFile ~/.ssh/id_ed25519   # 你的私钥（免密码登录的关键）
```

意思是："当我敲 `ssh gpu` 时，请用这把私钥，以 root 的身份登录 123.45.67.89。"配置好之后，`gpu` 这三个字母就等于那台服务器。

> ⚠️ **易踩坑：** 如果 `ssh gpu` 报 `Permission denied` 或超时，先检查 `~/.ssh/config` 里的 IP、用户名、私钥路径是否正确，以及私钥文件权限是否是 `600`（`chmod 600 ~/.ssh/id_ed25519`）。这一步属于你的服务器运维，教程假设它已配好。

后面所有脚本的核心都是一句话：**在 Mac 上敲命令，实际在 `gpu` 上执行。** 比如：

```bash
ssh gpu "nvidia-smi"
```

`nvidia-smi` 是查看 GPU 状态的命令。这行的意思是：登录 gpu，执行 `nvidia-smi`，把输出送回你的 Mac 终端。你试试，应该能看到一张 A800 显卡的表格。

---

## 1.3 同步脚本：`sync_to_gpu.sh`

改完代码，第一步是同步。完整命令（以后都写成 `make sync`，等价）：

```bash
bash scripts/sync_to_gpu.sh
```

打开这个脚本，核心只有一行（`rsync` 是"远程同步文件夹"的工具）。为了方便你对照，这里把脚本里的变量直接替换成了真实取值：

```bash
rsync -avz --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude 'book/' \
  --exclude 'data/' \
  ... \
  本地项目目录/  gpu:/root/stanford-cs336-study/
```

逐段翻译：

| 片段 | 意思 |
|---|---|
| `rsync` | 同步工具：只传**有变化**的文件，第二次跑飞快 |
| `-avz` | 三个开关打包：`-a` 保留文件属性递归同步，`-v` 显示过程，`-z` 压缩传输 |
| `--delete` | 服务器上多出来的、本地已删除的文件，也一并删掉（两边保持完全一致） |
| `--exclude ...` | 这些垃圾不同步：git 历史、Python 缓存、构建产物、数据集等 |
| `本地项目目录/` | 源：Mac 上的仓库根目录（脚本里用变量 LOCAL_DIR 自动算出） |
| `gpu:/root/stanford-cs336-study/` | 目标：`gpu` 机器上的项目目录（脚本里叫 REMOTE_DIR） |

`\` 是"一行写不下，换行接着写"的 shell 语法。跑完你会看到 `✅ 已同步到 gpu:/root/stanford-cs336-study`。

> 📌 **划重点：** `make sync` = 把 Mac 上的整个项目镜像到 GPU 服务器。改完代码先 sync，再跑测试——这是 18 周要重复几百次的肌肉记忆。

---

## 1.4 测试脚本：`gpu_pytest.sh`

第二步是跑测试。完整形式：

```bash
bash scripts/gpu_pytest.sh w01
```

打开脚本，核心也是一行（同样把变量替换成了真实取值——假设你传的第一个参数是 `w01`）：

```bash
ssh gpu "cd /root/stanford-cs336-study && IMPL=llmlab /root/miniconda3/bin/python -m pytest tests -k 'w01' -q"
```

逐段翻译：

| 片段 | 意思 |
|---|---|
| `ssh gpu "..."` | 登录 gpu，执行引号里的整串命令 |
| `cd /root/stanford-cs336-study` | 先进项目目录 |
| `IMPL=llmlab` | **关键**：设置一个叫 IMPL 的环境变量，值是 `llmlab`（默认，考你）或 `reference`（考参考答案） |
| `python -m pytest tests` | 用 pytest 跑 `tests/` 目录里的所有测试 |
| `-k 'w01'` | 你传的第一个参数 `w01` 被拼在这里："只跑名字含 w01 的测试" |
| `-q` | 安静模式，只输出摘要 |

### IMPL 环境变量：同一个考场，两份答卷

`IMPL`（implementation 的缩写）决定了**测试去考谁**。看 `tests/conftest.py`（pytest 的公共配置，每个测试运行前都会加载）里的这几行：

```python
IMPL = os.environ.get("IMPL", "llmlab")   # 读环境变量，默认 "llmlab"

def _mod(name: str):
    return importlib.import_module(f"{IMPL}.{name}")   # 动态加载 llmlab.torch_basics 或 reference.torch_basics
```

翻译：每个测试要考 `torch_basics` 模块时，会根据 IMPL 的值去加载 `llmlab/torch_basics.py`（你的答卷）或 `reference/torch_basics.py`（标准答案）。**同一套考题，考谁由 IMPL 决定。**

所以这两个命令的含义就清楚了：

```bash
bash scripts/gpu_pytest.sh w01            # IMPL=llmlab，考你写的代码
bash scripts/gpu_pytest.sh w01 reference  # IMPL=reference，考参考答案
```

Makefile 还给它们起了短名字（`K=` 是"给 make 传参"的写法）：

```bash
make gpu-test K=w01     # = 考你
make gpu-check K=w01    # = 考参考答案（check = 检查终点）
```

---

## 1.5 仪式：先看终点，再看起点

环境搭好了，我们来做一个全书只进行一次的仪式。

**第一步：同步代码。**

```bash
make sync
```

**第二步：见证终点——让参考答案上考场。**

```bash
bash scripts/gpu_pytest.sh w01 reference
```

你应该看到（数字可能略有出入）：

```text
tests/test_w01_torch_basics.py .............     [100%]

13 passed in 2.31s
```

13 个绿点，一个不缺。**这就是本周末你要到达的地方**——现在它由参考答案替你占着，本周结束时由你自己的代码占回来。

**第三步：看看起点——让你自己的战场上考场。**

```bash
bash scripts/gpu_pytest.sh w01
```

这次满屏通红：

```text
tests/test_w01_torch_basics.py FFFFFFFFFFFFF    [100%]

13 failed in 1.87s
```

每个 F 都是一句 `NotImplementedError: TODO: Week 1 —— ...`。别慌，**这不是失败，这是待办清单**——13 个红叉就是你本周的课表，后面四章会把它们一个一个变成绿的。

> 📌 **AI 联系：** "先跑一遍已知的正确答案，确认环境没问题"是 GPU 工程的第一生存法则。GPU 服务器的问题千奇百怪（驱动、CUDA 版本、网络），如果一上来就调自己的代码，你分不清错在你还是错在环境。**reference 全绿 = 环境无罪的证明**，从此报错只有一个嫌疑人：你的代码。这个习惯在 Week 10-13 的系统周会救你好几次。

> ⚠️ **易踩坑：** 改了代码忘了 `make sync` 就直接 `make gpu-test`——你跑的是服务器上的旧代码，改对了也红、改错了也绿。口诀：**改完必 sync，sync 完必测。**

---

## 动手练习

1. 在 Mac 终端跑 `ssh gpu "nvidia-smi"`，确认能看到 GPU 信息表格（如果这一步就卡住，先去修 ssh 配置，别往下走）。
2. 跑一遍完整流程：`make sync` → `bash scripts/gpu_pytest.sh w01 reference` → `bash scripts/gpu_pytest.sh w01`。把最后一行输出（几个 passed / 几个 failed）记在笔记里，本周结束再对比。
3. 打开 `scripts/gpu_pytest.sh`，找到开头给变量 K 赋值的那一行——那是 shell 语法"取第 1 个参数，没有就是空"。回答：执行 `bash scripts/gpu_pytest.sh "w01 or w02"` 时，服务器上实际跑的 pytest 命令长什么样？

## 参考答案

第 3 题：K 被拼成 `-k 'w01 or w02'`，服务器上实际执行的是：

```bash
IMPL=llmlab /root/miniconda3/bin/python -m pytest tests -k 'w01 or w02' -q
```

即"跑第 1、2 周的全部测试"。pytest 的 `-k` 支持用 `or`/`and`/`not` 组合关键字，18 周里你会经常用它只跑某几周。

卡住 20 分钟再看答案；脚本的细节不懂没关系，会用 `make sync` / `make gpu-test K=w01` 就达标。

---

环境就绪，战场已红。下一章正式进入 PyTorch：认识本周的主角——**张量（tensor）**，并写下你的前三个函数。

👉 **[第 2 章：张量是什么——从 numpy 到 torch](./02-张量是什么-从numpy到torch.md)**
