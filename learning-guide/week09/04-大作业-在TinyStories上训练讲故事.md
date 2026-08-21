# 第 4 章：大作业——在 TinyStories 上训练讲故事

> 本章你将：
> - 先看一遍"学前预览"：`scripts/toy_end_to_end.py` 在玩具语料上把全流程真跑通（已在 GPU 上验证）；
> - 走通 TinyStories 五步流水线：下载 → 训词表 → 编码 → 训练 → 生成，每步都有完整命令和预期输出；
> - 给自己的小 GPT 挑一套"几分钟练完"的合理配置；
> - 思考一个真问题：训练到底什么时候该停。

---

## 4.1 学前预览：玩具版端到端，先见证一遍奇迹

在动真格之前，仓库里有一个已经**在 GPU 服务器上真跑验证过**的脚本 `scripts/toy_end_to_end.py`。它把 Week 3-9 的所有零件串了一遍，语料是程序自动拼的"模板句"（5 个主语 × 5 个动词 × 5 个宾语 × 5 个结尾，随机组合 6000 句）：

```text
the cat sat on the mat and purred.<|endoftext|>a fish ran past a log again.<|endoftext|>...
```

脚本四步走，每一步用的都是你亲手写过（或正在写）的函数：

| 步骤 | 代码里调的函数 | 来自 |
|---|---|---|
| 1. 训 BPE | `bpe.train_bpe` + `bpe.Tokenizer` | Week 4 |
| 2. 建模型 | `transformer.TransformerLM`（143K 参数的小不点） | Week 7 |
| 3. 训练 300 步 | `AdamW` + `cosine_lr_schedule` + `get_batch` + `cross_entropy` + `gradient_clipping` | Week 8 |
| 4. 生成 | `generation.generate`（贪心） | **本周** |

在 GPU 服务器上跑：

```bash
cd /root/stanford-cs336-study && /root/miniconda3/bin/python scripts/toy_end_to_end.py
```

你会看到类似这样的输出（真实运行结果，数字可能因环境略有出入）：

```text
语料：299329 字符
BPE：词表 280，编码后 66013 tokens
模型参数：143K | 设备 cuda
step    0 | loss 5.6766
step   50 | loss 2.0354
...
step  250 | loss 0.3801
loss: 头 20 步 4.4536 → 末 20 步 0.3419 | ppl 1.41
生成样例： sat on the mat and barked.
✅ 端到端冒烟测试通过
```

盯住最后一行：**模型讲完了一个语法正确、符合模板的故事片段**——`the cat` 开头，它接出 `sat on the mat and barked.`。这只 143K 参数的小模型，从随机噪声开始，300 步就学会了这套语料的全部规律。

它的真实 loss 曲线长这样（右侧橙色副轴就是第 3 章的困惑度）：

![玩具语料上的真实训练曲线：loss 与困惑度](../../figures/out/w09d3_toy_training.png)

读图三个要点：

1. **起点 loss ≈ 5.35（ppl ≈ 211）**：词表 280，瞎猜的理论值就是 ppl 280——刚初始化的模型约等于瞎猜，合理。
2. **前 50 步雪崩式下降**：模板句的规律（主语后接动词、句尾出句号）太简单，模型很快抓住。
3. **终点 loss ≈ 0.35（ppl ≈ 1.4）后进入平台期**：剩下这点 loss 是"不可约减"的——同一个主语后面确实有 5 种动词都可能出现，模型只能摊概率，没法再确定（回忆第 3 章：ppl 到不了 1）。

> 📌 **划重点：** 一条健康的训练曲线 = 起点在"瞎猜 ppl"附近 → 快速下降 → 在平台期躺平。终点平台的高度由语料本身的"不可预测性"决定，不是 bug。

---

## 4.2 正戏开场：TinyStories 五步流水线

玩具语料只是彩排。现在换真家伙：**TinyStories**——一个由 GPT-4 生成的英文小故事数据集，词汇限定在三四岁小孩的水平，句短、事完整，是小模型练习"讲故事"的最佳靶场。整套流水线五步，每步一个脚本，全部在 GPU 服务器上执行：

```text
原始文本 (.txt)
  │  ① download_data.sh      下载 train + valid 两个文件
  ▼
词表 (.pkl)
  │  ② train_tokenizer.py    在 train 子集上训 BPE（Week 4 的成果）
  ▼
token 流 (.npy)
  │  ③ encode_corpus.py      用②的词表把文本编码成 id 数组（train 和 valid 各一份）
  ▼
模型存档 (.pt)
  │  ④ train_lm.py           训练（Week 5-8 的零件总动员）
  ▼
故事文本
     ⑤ 生成脚本              加载存档，给 prompt，让它讲（本周的成果）
```

### 第 ① 步：下载数据

```bash
bash scripts/download_data.sh
```

脚本通过 ssh 在服务器上从镜像站下载两个文件到 `data/`：训练集 `TinyStoriesV2-GPT4-train.txt`（约 2GB，不用慌，我们只用子集）和验证集 `TinyStoriesV2-GPT4-valid.txt`。成功会看到：

```text
✅ 下载完成：
-rw-r--r-- 1 root root 2.1G ... TinyStoriesV2-GPT4-train.txt
-rw-r--r-- 1 root root  25M ... TinyStoriesV2-GPT4-valid.txt
```

### 第 ② 步：训练 BPE 词表

```bash
cd /root/stanford-cs336-study
IMPL=llmlab /root/miniconda3/bin/python scripts/train_tokenizer.py \
    --input data/TinyStoriesV2-GPT4-train.txt \
    --vocab-size 2000 --max-chars 5000000 \
    --out data/tokenizer_tinystories.pkl
```

逐个参数讲：

- `IMPL=llmlab`：用**你自己**的 Week 4 实现（脚本默认 `reference`；你的 w04 测试全绿后，请自豪地换上 `llmlab`）。
- `--vocab-size 2000`：教学推荐 1000-2000。词表小，模型小、训练快、故事照样讲得通（TinyStories 词汇本来就简单）。
- `--max-chars 5000000`：只用前 500 万字符（约 5MB）训词表——教学规模足够，全量 2GB 太慢。

你会看到类似：

```text
读入 5000000 字符，开始训练 BPE（目标词表 2000）...
完成：2000 个 token，1744 条合并规则
已保存：data/tokenizer_tinystories.pkl
```

（256 个字节 + 1744 条合并 + 特殊 token `<|endoftext|>` ≈ 2000，对得上 Week 4 的账。）

### 第 ③ 步：编码语料

train 和 valid **各编一份**（第 3 章的纪律：评估用 valid）：

```bash
IMPL=llmlab /root/miniconda3/bin/python scripts/encode_corpus.py \
    --tokenizer data/tokenizer_tinystories.pkl \
    --input data/TinyStoriesV2-GPT4-train.txt \
    --out data/tinystories_train_tokens.npy --max-chars 20000000

IMPL=llmlab /root/miniconda3/bin/python scripts/encode_corpus.py \
    --tokenizer data/tokenizer_tinystories.pkl \
    --input data/TinyStoriesV2-GPT4-valid.txt \
    --out data/tinystories_valid_tokens.npy --max-chars 2000000
```

你会看到进度条滚动，最后类似：

```text
已保存 5234567 tokens → data/tinystories_train_tokens.npy
```

产物是 `uint16` 的一维 id 数组（Week 8 的 `get_batch` 用 memmap 直接读，2GB 也不进内存）。注意 train 用了前 2000 万字符、valid 只用前 200 万——评估不需要那么多。

### 第 ④ 步：训练

```bash
IMPL=llmlab /root/miniconda3/bin/python scripts/train_lm.py \
    --data data/tinystories_train_tokens.npy --vocab-size 2000 --steps 3000 \
    --d-model 128 --num-layers 2 --num-heads 4 --d-ff 320 \
    --batch-size 32 --context-length 64 --lr 3e-3 \
    --checkpoint-out ckpt_tinystories.pt
```

这套推荐配置的讲究：

| 旋钮 | 取值 | 为什么 |
|---|---|---|
| `vocab-size` | 2000 | **必须和第②步一致**，否则 embedding 形状对不上 |
| `d-model` | 128 | 推荐区间 128-256；再大训练变慢，提升却不明显 |
| `num-layers` | 2 | 推荐 2-4 层；层数少、语料简单，够用了 |
| `steps` | 3000 | 几千步在 A800 上只要几分钟 |
| `context-length` | 64 | 小故事句子短，64 的窗口足够 |

你会看到类似：

```text
数据 5234567 tokens | 设备 cuda | 实现 llmlab
模型参数：1.23M
step     0 | loss 7.6023 | lr 6.00e-05 | grad_norm 23.41 | 0.8s
step    50 | loss 6.1234 | lr 3.00e-03 | grad_norm 8.12 | 4.2s
...
step  2999 | loss 1.8432 | lr 3.00e-04 | grad_norm 1.05 | 168.5s
已保存存档：ckpt_tinystories.pt
最终 loss（末 50 步平均）：1.8102
```

对照第 3 章的地图读数：起点 loss 7.6 ≈ ln(2000)，正是"在 2000 个候选里瞎猜"的水平；终点 1.8 对应 ppl ≈ 6.1——"平均在 6 个候选里犹豫"，对小故事语料来说已经相当有把握。每行的 `grad_norm`（梯度裁剪前的总范数）是 Week 8 的小彩蛋：前期十几、后期降到 1 附近，说明训练越来越稳。

### 第 ⑤ 步：生成故事

写一个几行的小脚本（比如存成 `scripts/gen_story.py`），把 Week 4 的分词器、Week 7 的模型、本周的 `generate` 组装起来：

```python
import pickle
import torch
from llmlab.bpe import Tokenizer
from llmlab.transformer import TransformerLM
from llmlab.training import load_checkpoint
from llmlab.generation import generate

device = "cuda" if torch.cuda.is_available() else "cpu"
bundle = pickle.load(open("data/tokenizer_tinystories.pkl", "rb"))
tok = Tokenizer(bundle["vocab"], bundle["merges"], bundle["special_tokens"])

model = TransformerLM(vocab_size=2000, d_model=128, num_layers=2,
                      num_heads=4, d_ff=320, max_seq_len=256).to(device)
load_checkpoint("ckpt_tinystories.pt", model)

prompt = tok.encode("Once upon a time, there was a little cat named Lily.")
eos_id = tok.id_of[b"<|endoftext|>"]   # id_of：词表 bytes → id 的反查表（Week 4 建的）
gen = torch.Generator(device=device).manual_seed(42)
out = generate(model, prompt, max_new_tokens=80, temperature=0.8, top_p=0.9,
               eos_id=eos_id, max_context=256, generator=gen, device=device)
print(tok.decode(out[len(prompt):]))
```

跑起来你会看到类似（每次不一样，这才是采样的乐趣）：

```text
 One day, Lily went to the park with her mom. She saw a big red ball under a tree.
 Lily wanted to play with the ball, but it was too high. She asked her mom for help...
```

语法完整、情节连贯、还有起承转合——**这是一个从随机权重开始、你用自己写的每一行代码训练出来的模型讲的故事。** 调调 `temperature` 和 `top_p` 再跑几次：0.3 时它会保守到接近复读，1.5 时开始胡说八道，0.8 配 0.9 是个甜区——第 2 章的理论，现在全成了你手里的手感。

> ⚠️ **易踩坑：** 生成脚本报形状错误，九成是**模型配置和第④步训练时不一致**——`d_model`、层数、`vocab_size` 有一个对不上，`load_checkpoint` 就会拒绝灌权重。把配置从训练命令里原样抄过来，别凭记忆敲。

> 📌 **AI 联系：** 你刚走完的这条五步流水线，就是真实大模型公司生产流水线的微缩版——下载/清洗语料（Week 15 会深挖）、训分词器、编码成 token 流、大规模训练、采样生成。真实版本只是把"分钟"换成"月"、把 1.2M 参数换成几千亿、把这五步各换成一个团队的饭碗。流程的骨架，你已经全见过了。

> 💡 **你可能会问：为什么 TinyStories 模型几 MB 就能讲故事，而 ChatGPT 要几千亿参数？**
>
> 因为 TinyStories 的世界极小：几百个词、几种句型、"好人有好报"的情节套路。把世界缩小，智能的门槛就跟着缩小——这正是这个数据集的发明者（微软研究院，2023）想证明的观点：**能力可以脱离规模单独研究**。真实世界的语言无边无际，才需要巨型模型。Week 14 的 scaling law 会把"模型多大配多少数据"算成精确的账。

---

## 4.3 思考题：什么时候该停训？

回看 4.1 的曲线：loss 降到平台期后，继续训基本不动。继续烧电没有意义，但更隐蔽的坏处是——**可能越训越糟**（在 train 上继续降、在 val 上开始升，就是第 3 章的过拟合）。判断"该停了"的实操信号：

1. val loss 连续几百步不再下降（甚至回升）；
2. train 和 val 的 gap 开始拉大；
3. 生成样例的质量肉眼可见地不再改善。

工业界给这个做法起了个名：**early stopping（早停）**——别等 loss 归零，在 val 最好的时候收手。我们脚本的 cosine 学习率把终点压到 `min_lr`，本身就有"温柔着陆"的效果。

---

## 动手练习

1. 在 GPU 服务器上完整走一遍 4.2 的五步流水线（用 `IMPL=llmlab`，哪一步因为没全绿而卡住，就先 `IMPL=reference` 跑通流程，回头再补）。训练完成后按第 3 章的方法算出你的 val ppl，记下来。
2. 实验题：固定其他配置，分别用 `temperature` 0.3 / 0.8 / 1.3 各生成 3 个故事，描述你观察到的差异（复读？跑题？）。
3. 思考题：如果第②步把 `--vocab-size` 改成 8000，第④步会发生什么？训练会变快还是变慢？最终 ppl 一定会更低吗？

## 参考答案

第 1 题：无标准答案，val ppl 练到个位数即为成功。卡住时对照各章节的"参考答案"指引（`reference/` 同名文件），老规矩：卡住 20 分钟再看。

第 2 题：0.3 应观察到情节雷同、措辞保守、常出现循环句；1.3 应观察到偶发的乱词、跑题、前后人物对不上；0.8 介于两者之间——和第 2 章那张温度图的预测一致。

第 3 题：词表 8000 → embedding 和 lm_head 变大（参数量上涨），每步前向更贵，训练变慢；同样的语料，每个 token 出现的平均次数变少，词表更难训充分。最终 ppl **不一定**更低——数字上 ppl 会降（候选多了熵的记账方式不同），但**跨词表比 ppl 没有意义**（第 3 章的纪律），真正的裁判是生成质量。教学规模下 1000-2000 是甜区。

---

🎉 **A1 通关！** 从 Week 1 的第一个张量，到今天会讲故事的 GPT，CS336 第一个大作业的全部内容你都亲手实现了。休息一晚——下周进入 A2 系统篇，我们给这台机器装上涡轮增压：GPU 思维、性能剖析、Triton、FlashAttention。

👉 **[Week 10：GPU 思维与性能剖析](../week10/README.md)**
