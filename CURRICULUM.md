# 课程大纲与写作说明书（给教程子 agent 的作业手册）

> 本文档是《从零造一个大语言模型：CS336 动手教程》的**总纲**。每周由一个独立的子 agent 负责撰写，
> 请严格遵守本文档的约定，保证 18 周风格一致、章节之间严丝合缝。

---

## 1. 读者画像（写作前必读）

- **身份：会写代码但 ML 零基础的开发者。** 正在学 Stanford CS336，但官方作业直接做不动。
- **Python：较生疏。** 能看懂基本代码，但类、装饰器、生成器、切片这些**用到时必须当场解释**；
  numpy 只在 matrix-intuition 里浅浅用过。**禁止不加解释地使用高级特性**（列表推导可以，但 itertools、
  装饰器、闭包、生成器必须配一两句"这是什么"的说明）。
- **PyTorch：没用过。** Week 1-2 从零教；之后用到新 API（view/transpose/gather/register_buffer 等）
  第一次出现时都要一句话讲清楚。
- **数学：线性代数有 matrix-intuition 水平的直觉**（向量、矩阵=变换、点积=相似度、玩具 attention/RoPE、
  numpy 两层网络训练 XOR 都学过）；**微积分/概率论全忘了**——导数、链式法则、期望、KL 散度等
  **用到时现场从零讲**（融入式现用现讲，不许说"请自行复习"）。
- **CUDA/GPU：零基础。** Week 10-11 从硬件直觉教起。
- **强化学习：零基础。** Week 17 专门启蒙。
- **每周投入 10+ 小时**，每章可以写长、配练习。
- **主线哲学**（贯穿全书）：
  - 所有东西都亲手实现一遍才算学会——"不调包"是本分；
  - 每个系统/算法设计都要回答"它解决了什么具体问题"（动机先行）；
  - 矩阵 = 变换、点积 = 相似度、训练 = 顺梯度调参（matrix-intuition 的直觉在这里直接复用）。

## 2. 仓库布局（写章节时引用的路径）

```
stanford-cs336-study/
├── learning-guide/weekNN/  ← 你写的东西在这里（教程正文，mdbook）
├── llmlab/                 ← 读者的战场：函数体 raise NotImplementedError("TODO ...")，读者自己填
├── reference/              ← 参考答案：完整实现（写作时以它为准，代码已定稿、已通过全部 132 个测试）
├── tests/                  ← 测试（已定稿：test_w01_* … test_w18_*）
├── figures/gen_*.py        ← 生图脚本（已定稿，图片已生成在 figures/out/）
├── figures/out/*.png       ← 教程里引用的图片
├── scripts/                ← sync_to_gpu.sh / gpu_pytest.sh / train_lm.py / toy_end_to_end.py 等
└── material/               ← 参考资料
```

**代码与测试已经全部定稿并在 GPU 服务器上验证通过（reference 全绿），子 agent 只写教程，不要改代码、测试、图片脚本。**
如果发现代码确有 bug，在交付说明里报告，不要自行修改。

### 各周代码模块对照表

| 周 | 战场文件 | 测试文件 | 关键函数/类 |
|---|---|---|---|
| W1 | llmlab/torch_basics.py | test_w01_torch_basics.py | make_tensor/add/matmul/row_sums/broadcast_add_row/l2_normalize_rows/cosine_matrix/causal_mask/sum_of_squares/value_and_grad/gpu_available/to_device |
| W2 | llmlab/first_net.py | test_w02_first_net.py | mse_loss/TwoLayerNet/train_step/train/predict/accuracy/make_xor/iterate_batches |
| W3 | llmlab/bpe.py（前半） | test_w03_bpe_basics.py | text_to_bytes/bytes_to_text/count_pairs/most_frequent_pair/merge/train_bpe_toy |
| W4 | llmlab/bpe.py（后半） | test_w04_bpe_tokenizer.py | pre_tokenize/train_bpe/Tokenizer(encode/_encode_word/decode) |
| W5 | llmlab/modules.py | test_w05_modules.py | Linear/Embedding/RMSNorm/silu/SwiGLU |
| W6 | llmlab/attention.py | test_w06_attention.py | softmax/scaled_dot_product_attention/RotaryPositionalEmbedding |
| W7 | llmlab/transformer.py | test_w07_transformer.py | MultiHeadSelfAttention/TransformerBlock/TransformerLM/num_parameters |
| W8 | llmlab/training.py | test_w08_training.py | cross_entropy/perplexity/AdamW/cosine_lr_schedule/gradient_clipping/get_batch/save_checkpoint/load_checkpoint |
| W9 | llmlab/generation.py | test_w09_generation.py | softmax_with_temperature/top_p_filter/sample_token/generate |
| W10 | llmlab/benchmarking.py | test_w10_benchmarking.py | matmul_flops/tensor_bytes/adamw_memory_bytes/arithmetic_intensity/time_operation/mixed_precision_matmul |
| W11 | llmlab/triton_kernels.py | test_w11_triton.py | _add_kernel/vector_add/_softmax_kernel/triton_softmax |
| W12 | llmlab/flash_attention.py | test_w12_flash.py | flash_attention_torch/_flash_fwd_kernel/flash_attention_triton |
| W13 | llmlab/distributed.py | test_w13_distributed.py | init_process_group_gloo/all_reduce_sum/average_gradients/SimpleDDP |
| W14 | llmlab/scaling.py | test_w14_scaling.py | compute_budget_flops/fit_power_law/predict_power_law/fit_isoflop_min |
| W15 | llmlab/data_processing.py | test_w15_data.py | extract_text_from_html/exact_dedup/shingles/jaccard_similarity/minhash_signature/lsh_candidates/ngram_overlap_ratio |
| W16 | llmlab/sft.py | test_w16_sft.py | tokenize_prompt_and_output/sft_collate/masked_cross_entropy |
| W17 | llmlab/rl_basics.py | test_w17_rl_basics.py | discounted_returns/normalize/policy_gradient_loss/kl_divergence |
| W18 | llmlab/grpo.py | test_w18_grpo.py | sequence_logprobs/compute_group_advantages/clip_surrogate_loss/k3_kl/grpo_loss |

## 3. 写作风格（统一要求）

1. **口语化、说人话。** 像一位耐心的朋友在讲解。允许"你可能会想…""慢着！"这类对话感。
2. **每个概念：动机（解决什么问题）→ 生活类比/直觉 → 严格定义 → 代码 → 测试验证。** 动机先行，定义殿后。
3. **多用表格**总结对比、多用编号步骤；代码逐行/逐段讲解（读者 Python 生疏）。
4. **固定盒子**：
   - `> 📌 AI 联系：`——本节内容在真实 LLM 里的落点；
   - `> 💡 你可能会问：`——预判读者困惑并解答；
   - `> ⚠️ 易踩坑：`——常见错误；
   - `> 📌 划重点：`——一句话总结本节。
5. **不许要求读者证明任何东西。** 只建立直觉；出现"证明留给有兴趣的读者"即可。
6. **数学公式用 LaTeX**（mdBook 已启用 MathJax 3，`theme/head.hbs`）：行内 `$...$`、独立行 `$$...$$`；等号对齐用 `$$ \begin{aligned} ... \end{aligned} $$`；矩阵用 `\begin{bmatrix}`；中文操作数用 `\text{...}` 包裹。**代码块（```python/```bash/命令输出）与行内代码中的内容绝不放 `$`。** 常用映射：×→`\times`、·→`\cdot`、≈→`\approx`、≠→`\neq`、→→`\to`、√→`\sqrt{}`、分数→`\frac{}{}`、下标 x₁→`x_1`、上标 x²→`x^2`、转置→`^T`。**⚠️ 公式内换行必须写 `\\\\`（四个反斜杠）**：mdBook 的 Markdown 渲染会吃掉一层反斜杠。
7. **每章结尾固定小节**：
   - `## 动手练习`：1-3 个练习（写 `llmlab/xxx.py` 里的函数 + 跑测试命令 `bash scripts/gpu_pytest.sh wNN`）；
   - `## 参考答案`：一句话指向 `reference/` 同名文件，提示"卡住 20 分钟再看"；
8. 每章开头放一行 `> 本章你将：` 的导读，列出 3-5 个收获。
9. **术语首次出现给直觉解释**；读者数学只补过 matrix-intuition，微积分/概率现用现讲（例如：Week 8 讲交叉熵前先讲"概率→信息量→期望"十分钟速成；Week 17 讲策略梯度先讲"期望"和"对数导数技巧"的直觉）。

## 4. 图片政策（硬性要求）

- **凡涉及精确坐标、几何位置、架构、流程的图，一律用仓库里已生成的 PNG**，**禁止 ASCII 图**。
- 图片引用方式：章节在 `learning-guide/weekNN/` 下，路径写作：`![配图说明](../../figures/out/w06d1_causal_mask.png)`
- 允许 ASCII 的唯一场景：**与坐标无关的纯文本示意**（如 token 序列、目录树、代码注释、命令输出）。
- 若某章确实需要新图：可以**新增** `figures/gen_wNNdM_*.py` 脚本（模仿现有脚本：`sys.path.insert` 开头、用 `figures._common` 的助手函数、中文字体已配置），在 Mac 本地运行生成 PNG 后引用；**生图脚本必须保留在仓库里**，且生成后必须**用看图工具检查没有文字遮挡线条/溢出**再交付。
- 现有图片清单（`figures/out/`，写作时确认你的周内图都被引用）：
  - W1: w01d1_broadcast.png, w01d2_autograd_graph.png
  - W2: w02d1_train_loop.png, w02d2_xor.png, w02d3_loss_curve.png
  - W3: w03d1_utf8.png, w03d2_bpe_merges.png
  - W4: w04d1_pipeline.png
  - W5: w05d1_swiglu.png, w05d2_rmsnorm.png
  - W6: w06d1_causal_mask.png, w06d2_rope_pairs.png, w06d3_sdpa_flow.png
  - W7: w07d1_architecture.png, w07d2_params.png
  - W8: w08d1_cross_entropy.png, w08d2_optimizers.png, w08d3_lr_schedule.png
  - W9: w09d1_temperature.png, w09d2_top_p.png, w09d3_toy_training.png
  - W10: w10d1_roofline.png, w10d2_memory_hierarchy.png, w10d3_precision.png
  - W11: w11d1_grid_block.png, w11d2_softmax_kernel.png
  - W12: w12d1_flash_tiling.png, w12d2_online_softmax.png, w12d3_memory_compare.png
  - W13: w13d1_ring_allreduce.png, w13d2_ddp.png
  - W14: w14d1_power_law.png, w14d2_isoflop.png, w14d3_lr_sweep.png
  - W15: w15d1_minhash.png, w15d2_lsh.png, w15d3_pipeline.png
  - W16: w16d1_loss_mask.png
  - W17: w17d1_rl_loop.png, w17d2_clip.png
  - W18: w18d1_grpo_flow.png, w18d2_course_map.png

## 5. 章节文件命名（必须与 SUMMARY.md 完全一致）

`SUMMARY.md` 已经定死了每章的文件名（含中文），**一个字都不能差**。每周要写的文件清单见下面第 6 节。
每周目录是 `learning-guide/weekNN/`（两位数周号，如 week01、week13）。

## 6. 每周任务分派

### Week 1：PyTorch 启蒙——从 numpy 到会"自己求导"的张量

| 文件 | 主题与要点 |
|---|---|
| 00-总览-从大语言模型倒推的学习路线.md | CS336 五个 assignment 是什么；18 周地图；读者画像自查（Python 生疏/没用过 PyTorch 都没关系）；怎么用本教程（llmlab/reference/tests 三件套、Mac 写+GPU 跑的工作流）；承诺"会 Python 基础就够" |
| 01-环境搭建-Mac写代码GPU跑测试.md | ssh gpu 是什么；`make sync` / `make gpu-test K=w01` / `make gpu-check` 的用法与原理（rsync、IMPL 环境变量机制逐个讲）；先跑 `IMPL=reference` 看全绿（见证终点），再跑默认看全红（战场现状） |
| 02-张量是什么-从numpy到torch.md | tensor = 会求导的 numpy 数组；dtype（float32/long）、shape、device（cpu/cuda）；make_tensor/add/matmul；和 matrix-intuition 的矩阵直觉接上 |
| 03-张量运算与广播.md | 逐元素运算、广播规则（从右往左对齐）；row_sums/broadcast_add_row/l2_normalize_rows/cosine_matrix（点积=相似度复习，预告 attention 的 QK^T）；图 w01d1_broadcast.png |
| 04-自动求导-会自己算梯度的张量.md | 从 matrix-intuition W8 的数值梯度引入："捅一捅"太慢 → 自动求导；计算图直觉（图 w01d2_autograd_graph.png）；requires_grad/backward/.grad 三步曲；value_and_grad/sum_of_squares；**现场补导数直觉**（斜率=变化率，10 分钟版） |
| 05-动手实战-torch_basics全绿.md | causal_mask（预告 Week 6 因果掩码）、to_device/gpu_available；逐个函数过一遍思路 + 跑 `bash scripts/gpu_pytest.sh w01` 到全绿；常见报错速查表（shape 不对、dtype 不对、CUDA 不可用） |

README.md 要求：本周定位、目录表、"学完你会得到什么"、常用命令速查（sync/gpu-test/gpu-check）。

### Week 2：第一个 PyTorch 神经网络——nn.Module 与训练循环

| 文件 | 主题与要点 |
|---|---|
| 01-从numpy到nnModule-重写两层网络.md | 对照 matrix-intuition W8 的 numpy TwoLayerNet：nn.Module 是什么（参数的容器）；nn.Linear；forward；mse_loss；**不用手算梯度了** |
| 02-损失函数与优化器.md | 损失是参数的函数（复习）；optimizer 是替你更新参数的管家；torch.optim.SGD；parameters() 是什么 |
| 03-训练循环五部曲.md | zero_grad→forward→loss→backward→step 逐步讲（为什么要 zero_grad：梯度默认累加）；图 w02d1_train_loop.png；train_step/train 实现 |
| 04-动手实战-XOR与批次训练.md | make_xor/predict/accuracy；训练 3000 步看 loss 下降、四类全分对（图 w02d2_xor.png 决策边界、w02d3_loss_curve.png）；**教学点：换个种子可能卡在平坦区**（这就是局部最优，预告 Week 8 优化器）；iterate_batches 手动 DataLoader |
| 05-AI联系-这条训练循环就是一切.md | 📌 从 XOR 到 GPT：同一个循环，只是模型更大、数据更多；预告 Week 3 文本怎么变成数字 |

### Week 3：文本怎么变成数字——Unicode、字节与 BPE 原理

| 文件 | 主题与要点 |
|---|---|
| 01-计算机怎么存文字-Unicode与UTF8.md | ASCII → Unicode 码点 → UTF-8 变长编码（图 w03d1_utf8.png："你"=3 字节）；text_to_bytes/bytes_to_text；为什么中文要 3 个字节 |
| 02-为什么需要token-词表大小的权衡.md | 按词切：词表爆炸、OOV；按字符/字节切：序列太长；token 是折中；词表大小与序列长度的跷跷板；📌 真实模型词表规模（GPT-2 50257、Llama 128k） |
| 03-BPE算法原理-不断合并最常见的一对.md | 手算例子（教程用 "abababab" 这种小例子走一遍）；count_pairs/most_frequent_pair/merge 三件套；图 w03d2_bpe_merges.png；并列时取字典序更大（确定性） |
| 04-动手实战-玩具版BPE.md | train_bpe_toy 实现；跑 `bash scripts/gpu_pytest.sh w03`；在几句话上训练并观察合并顺序；思考题：为什么玩具版在真实语料上慢（预告 Week 4） |

### Week 4：手写 BPE 分词器

| 文件 | 主题与要点 |
|---|---|
| 01-预分词与特殊token.md | 为什么不能整段直接合（会跨词边界合出奇怪的东西）；GPT-2 正则逐段讲（\p{L} 等，读者不熟正则，给"翻译"）；pre_tokenize；特殊 token（<br>endoftext<br> 写成 `\|<\|endoftext\|>` 注意转义）不参与合并 |
| 02-高效BPE训练-词频表与增量更新.md | 三个数据结构（word_freq/pair_count/pair_words）逐个讲为什么需要；合并时只更新受影响的词（增量更新）；图 w04d1_pipeline.png；train_bpe 完整实现分步讲解 |
| 03-编码与解码-encode和decode.md | rank 的概念（先合并的优先级高）；_encode_word 反复找最小 rank 对；词级缓存；decode 的 errors="replace"（半个 UTF-8 字符显示为 �）；Tokenizer 类逐个方法讲 |
| 04-动手实战-在真实语料上训练词表.md | 跑 `bash scripts/gpu_pytest.sh w04`；用 scripts/train_tokenizer.py 在 TinyStories 子集上训练词表；观察前 20 个合并出来的 token（都是常见英文片段）；思考题：词表 1000 vs 50000 的取舍 |

### Week 5：Transformer 部件（上）——线性层、嵌入、归一化

| 文件 | 主题与要点 |
|---|---|
| 01-Linear-不带偏置的线性变换.md | y = xWᵀ 就是 matrix-intuition W3 的变换；权重形状 (d_out, d_in) 的"行=配方"读法；为什么现代 LLM 不要 bias；截断正态初始化（std=√(2/(d_in+d_out))，一句话动机：让输出尺度不随维度膨胀）；实现 Linear |
| 02-Embedding-查表得到坐标.md | embedding = 给每个 token 找坐标（matrix-intuition W1D5/W2 复习）；one-hot @ W = 查表；weight[ids] 索引魔法；实现 Embedding |
| 03-RMSNorm-统一尺子.md | 为什么要归一化（数值范围飘 → 训练不稳，直觉版）；均方根的定义（先补"平方的平均再开方"）；和 LayerNorm 的区别一句话；fp32 计算的工程细节；图 w05d2_rmsnorm.png；实现 RMSNorm |
| 04-SwiGLU-带门的前馈网络.md | FFN 是干嘛的（每个位置独立的"思考"）；SiLU = x·sigmoid(x)（画一下形状，比 ReLU 平滑）；门控直觉：w1 决定放多少过去、w3 提供内容；d_ff ≈ 8/3·d_model 取 64 倍数的来历一句话；图 w05d1_swiglu.png；实现 silu/SwiGLU；跑 `bash scripts/gpu_pytest.sh w05` |

### Week 6：Transformer 部件（下）——注意力与位置编码

| 文件 | 主题与要点 |
|---|---|
| 01-数值稳定的softmax.md | matrix-intuition W6D3 复习；为什么减最大值（exp(1000) 溢出）；softmax 实现 + 四个性质测试讲读 |
| 02-缩放点积注意力-工业版.md | 从 matrix-intuition 的 MiniAttention 到工业版：batch 维、√d 缩放的理由（点积随维度变大，softmax 被压平的直觉）；图 w06d3_sdpa_flow.png；scaled_dot_product_attention 实现 |
| 03-因果掩码-不许偷看未来.md | 为什么 LM 不能看未来（训练时作弊）；下三角掩码；masked_fill(-inf) 为什么等效；图 w06d1_causal_mask.png；"改动未来不影响过去"的性质测试讲读 |
| 04-真实RoPE-多维多频率.md | matrix-intuition W6D5 玩具版复习（2D 旋转、相对位置）；真实版：d 维两两配对、频率 θ^(-2i/d)（图 w06d2_rope_pairs.png）；预计算 cos/sin 表 + register_buffer 是什么；实现 RotaryPositionalEmbedding；跑 `bash scripts/gpu_pytest.sh w06`；相对位置性质的测试讲读 |

### Week 7：组装 Transformer——你的第一个 GPT

| 文件 | 主题与要点 |
|---|---|
| 01-多头注意力.md | 为什么多头（不同头看不同模式，直觉+一句话例子）；形状之旅 (B,T,d)→(B,H,T,d_k) 逐步 view/transpose；四个投影；RoPE 只加 q/k；实现 MultiHeadSelfAttention |
| 02-TransformerBlock-残差与prenorm.md | 残差连接（梯度高速公路直觉，matrix-intuition 链接）；pre-norm vs post-norm 一句话；"全零输出投影时块=恒等"的测试讲读；实现 TransformerBlock |
| 03-完整LM-从token到logits.md | 图 w07d1_architecture.png 全图精读：embedding → N blocks → final norm → lm head；logits 是什么（每个候选 token 的打分）；实现 TransformerLM；跑 w07 测试 |
| 04-数数参数.md | num_parameters；手算公式对照表（embedding/attn/ffn 各多少，图 w07d2_params.png）；d_model/层数/词表对参数量的影响；📌 对照真实模型（7B 是怎么组成的） |

### Week 8：训练——交叉熵、AdamW 与训练循环

| 文件 | 主题与要点 |
|---|---|
| 01-交叉熵损失-概率与信息量现讲.md | **现讲**：概率→信息量（-log p）→交叉熵="给正确答案的概率取 -log 再平均"；图 w08d1_cross_entropy.png；数值稳定实现；perplexity = exp(CE) 的直觉（在几个候选里犹豫） |
| 02-AdamW从零实现-动量与二阶矩.md | 从 SGD 讲起：zigzag 问题 → 动量（惯性）→ 二阶矩（每个参数自适应步长）→ 偏差修正 → weight decay 解耦（AdamW vs Adam 一句话）；图 w08d2_optimizers.png；AdamW 逐行实现；与 torch.optim.AdamW 对拍的测试讲读 |
| 03-学习率曲线与梯度裁剪.md | warmup 为什么（开头参数乱，先小步）；cosine 衰减到 min_lr；梯度爆炸与裁剪（总范数等比缩）；图 w08d3_lr_schedule.png；实现 cosine_lr_schedule/gradient_clipping |
| 04-数据加载-memmap与get_batch.md | 语料编码成 .npy（scripts/encode_corpus.py 用法）；memmap 是什么（不把 2GB 读进内存）；x 与 y 错一位；get_batch 实现 |
| 05-训练循环与存档.md | save_checkpoint/load_checkpoint；scripts/train_lm.py 通读（把 W5-8 的零件全用上）；跑 `bash scripts/gpu_pytest.sh w08`；思考题：loss 突然 spike 可能是什么原因 |

### Week 9：生成与评估——让模型讲故事

| 文件 | 主题与要点 |
|---|---|
| 01-自回归生成.md | 一个 token 一个 token 往外蹦；kv-cache 是什么（一句话，本教程不实现）；max_context 截断；generate 主循环实现 |
| 02-采样策略-温度与topp.md | 贪心的问题（复读机）；温度（图 w09d1_temperature.png）；top-p 核采样（图 w09d2_top_p.png，**现讲累积概率**）；multinomial 采样；三个函数实现 |
| 03-困惑度评估.md | perplexity 复习；train/val 分开评估的意义（过拟合一句话）；用 checkpoint 评估 val loss |
| 04-大作业-在TinyStories上训练讲故事.md | 完整流程：download_data.sh → train_tokenizer.py → encode_corpus.py → train_lm.py（给推荐配置：vocab 1000-2000、d_model 128-256、2-4 层、几千步，A800 上几分钟）；生成故事；图 w09d3_toy_training.png；思考题：什么时候该停训 |

### Week 10：GPU 思维与性能剖析

| 文件 | 主题与要点 |
|---|---|
| 01-为什么GPU适合矩阵乘.md | CPU 几个大核 vs GPU 几千个小核；矩阵乘=大量独立乘加；内存层级（图 w10d2_memory_hierarchy.png）；带宽 vs 算力 |
| 02-FLOPs与显存-给训练算账.md | matmul_flops=2mnk；C≈6ND 公式推导（前向 2N+反向 4N）；AdamW 显存 4 份参数；算术强度与 roofline（图 w10d1_roofline.png）；实现 matmul_flops/tensor_bytes/adamw_memory_bytes/arithmetic_intensity |
| 03-性能剖析-找到瓶颈.md | time_operation 的正确计时（synchronize）；torch.profiler 简介（给一段可跑的示例代码与输出解读）；找到瓶颈再优化 |
| 04-混合精度训练.md | fp32/fp16/bf16 位布局（图 w10d3_precision.png）；为什么 bf16 范围大但精度低；autocast；实现 mixed_precision_matmul；跑 `bash scripts/gpu_pytest.sh w10` |

### Week 11：Triton 入门——用 Python 写 GPU kernel

| 文件 | 主题与要点 |
|---|---|
| 01-CUDA编程模型启蒙.md | grid/block/thread 三层模型（图 w11d1_grid_block.png）；kernel 是什么；Triton 为什么适合入门（不用管线程级细节）；@triton.jit 装饰器是什么（装饰器语法当场解释） |
| 02-第一个kernel-vector-add.md | _add_kernel 逐行讲：program_id、arange、mask、load/store；启动器 grid 计算；vector_add 实现；跑测试 |
| 03-第二个kernel-按行softmax.md | 一个 program 管一行；other=-inf 的 mask 填充；tl.max/tl.sum 归约；图 w11d2_softmax_kernel.png；triton_softmax 实现 |
| 04-性能对比与调试.md | 和 torch 原生对比耗时（用 Week 10 的 time_operation）；什么时候值得写 kernel（融合、省显存）；常见坑（非连续张量、类型）；跑 `bash scripts/gpu_pytest.sh w11` |

### Week 12：FlashAttention——注意力也可以省内存

| 文件 | 主题与要点 |
|---|---|
| 01-朴素注意力的瓶颈.md | N² 分数矩阵要落 HBM；图 w12d3_memory_compare.png；访存比计算贵（roofline 复习） |
| 02-在线softmax.md | 问题：softmax 需要看到全部分数才能归一化？→ 在线 softmax：边扫描边维护 m/l（推导一步步给，**现场补 logsumexp 技巧**）；图 w12d2_online_softmax.png |
| 03-PyTorch分块版Flash.md | flash_attention_torch 逐段实现（三个运行状态 + rescale）；与朴素版对拍；图 w12d1_flash_tiling.png |
| 04-Triton版FlashAttention.md | _flash_fwd_kernel 逐块讲（query 块 program、K 块循环、因果跳过对角线右侧）；input_precision="ieee" 的坑（TF32 精度）；跑 `bash scripts/gpu_pytest.sh w12`；backward 作为挑战题一句话 |

### Week 13：分布式训练——多张卡一起干活

| 文件 | 主题与要点 |
|---|---|
| 01-为什么需要分布式.md | 单卡算不动/存不下；数据并行直觉（两份副本各吃一半数据）；通信是代价 |
| 02-all-reduce-把大家的梯度加起来.md | all-reduce 语义；环形 all-reduce（图 w13d1_ring_allreduce.png）；gloo/nccl 后端一句话；实现 init_process_group_gloo/all_reduce_sum |
| 03-手写mini-DDP.md | average_gradients；SimpleDDP；多进程测试怎么跑的（mp.spawn 讲给读者）；真实 DDP 的 hook+重叠通信一句话；跑 `bash scripts/gpu_pytest.sh w13` |
| 04-大模型时代的并行策略.md | FSDP（把参数也切开）、张量并行、流水线并行——概念导览（各一句话+适用场景），不实现；📌 Megatron/DeepSpeed 指路 |

### Week 14：Scaling Laws——用曲线预测大模型的表现

| 文件 | 主题与要点 |
|---|---|
| 01-loss曲线怎么读.md | train/val 曲线；欠拟合/过拟合迹象；lr 太大太小的曲线长什么样（图 w14d3_lr_sweep.png） |
| 02-超参扫描实战.md | 用 train_lm.py 扫 lr（给 3-5 个取值的脚本片段）；记录对比；网格搜索的代价 |
| 03-IsoFLOP分析.md | 固定算力预算：大模型少数据 vs 小模型多数据；U 形曲线（图 w14d2_isoflop.png）；fit_isoflop_min 实现；C≈6ND 复习 |
| 04-幂律拟合与外推.md | 幂律 y=a·x^b；log-log 变直线（接 matrix-intuition W7 最小二乘）；fit_power_law/predict_power_law；图 w14d1_power_law.png；📌 Chinchilla 最优（20 tokens/参数）一句话；跑 `bash scripts/gpu_pytest.sh w14` |

### Week 15：数据决定上限

| 文件 | 主题与要点 |
|---|---|
| 01-从网页到文本.md | HTML 抽取（_TextExtractor 已给定，讲 HTMLParser 工作方式）；实现 extract_text_from_html |
| 02-质量过滤与有害过滤.md | 分类器思路（CS336 用 fastText，我们讲特征+思路，不训练）；规则过滤例子；📌 "数据决定上限"的主题呼应 |
| 03-去重-MinHash与LSH.md | exact_dedup；近似重复为什么要模糊去重；shingles/Jaccard；MinHash 直觉（图 w15d1_minhash.png）；LSH 分桶（图 w15d2_lsh.png）；逐个实现 |
| 04-去污染-别偷看考题.md | 训练集混入评测集 = 作弊；n-gram overlap；ngram_overlap_ratio 实现；图 w15d3_pipeline.png 全流程回顾；跑 `bash scripts/gpu_pytest.sh w15` |

### Week 16：指令微调 SFT——从"补全机器"到"助手"

| 文件 | 主题与要点 |
|---|---|
| 01-预训练vs微调.md | 补全机器 vs 助手；指令数据的形态（prompt/response 对）；为什么接着训就会"学坏格式"——需要 mask |
| 02-指令数据与loss-mask.md | loss mask：prompt 部分不算损失（-100 约定）；图 w16d1_loss_mask.png；tokenize_prompt_and_output/sft_collate 实现 |
| 03-动手实战-SFT小模型.md | masked_cross_entropy 实现；**scripts/sft_example.py 逐段走读**（加法问答：预训练→SFT→回答损失 5.8→0.01，已在 GPU 验证）；跑 `bash scripts/gpu_pytest.sh w16` |
| 04-评估与常见坑.md | 自动评估 vs 人工抽查；灾难性遗忘一句话；数据质量>数量（LIMA 一句话） |

### Week 17：RL 启蒙——奖励、策略与梯度

| 文件 | 主题与要点 |
|---|---|
| 01-从监督学习到强化学习.md | 没有标准答案怎么办（开放性任务）；奖励/策略/轨迹的词汇表；图 w17d1_rl_loop.png；discounted_returns（**现讲折扣**） |
| 02-策略梯度直觉.md | "好回答加概率、坏回答减概率"；REINFORCE 的对数导数技巧（**现讲期望与 ∇log π = ∇π/π 的一步直觉**，不许堆公式）；normalize 优势；policy_gradient_loss 实现与符号检查测试讲读 |
| 03-KL散度-别跑太远.md | **现讲 KL**：分布差异的不对称度量；为什么 RLHF 要拉住模型（reward hacking 直觉）；kl_divergence 实现与手算 |
| 04-PPO与clip思想.md | 一步迈太大的危险；ratio = 新旧概率比；clip 把目标截平（图 w17d2_clip.png）；为 GRPO 铺垫（省掉 value model） |

### Week 18：GRPO 实战——让模型更会做题

| 文件 | 主题与要点 |
|---|---|
| 01-GRPO原理-组内相对比较.md | 从 PPO 到 GRPO：用"组内相对好坏"替代 value model；图 w18d1_grpo_flow.png；compute_group_advantages 实现 |
| 02-GRPO实现.md | sequence_logprobs；clip_surrogate_loss；k3_kl（与 W17 精确 KL 的关系一句话）；grpo_loss 组合；跑 `bash scripts/gpu_pytest.sh w18` |
| 03-动手实战-让模型更会做题.md | **scripts/grpo_toy.py 逐行走读**（10 候选回答的可学习分布，GRPO 200 步把 P(答对) 从 0.1 拉到 0.99，已在 GPU 验证）；讨论观察到的现象（KL 约束的作用、组内全错时没信号） |
| 04-结业总结-回望18周.md | 图 w18d2_course_map.png；A1-A5 全景清单（每周一句话）；下一步路线（读真实代码库 nanoGPT/vLLM/TRL、CS336 官方大作业、更大模型） |

### 各周 README.md 通用模板

每周 `learning-guide/weekNN/README.md` 必须包含：`本周定位/适合谁/承诺` 引言、`目录` 表（链接本周各章）、`一张图看懂本周`（引用一张本周 figures 图）、`学完你会得到什么`、`常用命令速查`（`bash scripts/gpu_pytest.sh wNN`）。

## 7. 交付清单（每个子 agent 必须做到）

1. 写完本周全部 `.md` 文件（`learning-guide/weekNN/README.md` + 第 6 节列出的各章，**文件名与 SUMMARY.md 逐字一致**）。
2. 每个动手章节必须有"动手练习 + 跑测试命令 + 参考答案指引"。
3. 章节内所有代码/测试/图片引用都**真实存在**：图片路径 `../../figures/out/*.png` 必须存在；**代码片段必须与 reference/ 里的实现一致**（引用真实函数签名，不要编造 API）。
4. 章节间互链用相对路径（`./03-....md` 或 `../week05/01-....md`）。
5. 写作语言：中文；代码注释中文；专业名词首次出现给中英对照（如"嵌入（embedding）"）。
6. 交付报告：列出写了哪些文件、引用了哪些图、对代码的 bug 报告（若有）。

## 8. 分周依赖提醒（写作时注意前后呼应）

- W1 预告 W2；W2D5 预告"文本怎么变成数字"（W3）；W3D4 预告高效版（W4）；W4 结尾预告 Transformer 部件（W5）；
- W5 是零件、W6 是零件、W7 组装——W5/W6 每章结尾都点一句"这个零件下周/下下周装在哪"；
- W6D4 RoPE 与 matrix-intuition W6D5 的呼应要点明（玩具版 → 真实版）；
- W8D2 AdamW 呼应 W2 的"换个种子会卡住"；W9 大作业把 W3-W8 全部串起来；
- W10 roofline 在 W12 复用；W11 的 kernel 套路是 W12 的直接铺垫；
- W14 用 W8 的训练脚本做扫描；W16 用 W9 的 checkpoint；W17 的 clip 是 W18 的直接铺垫；
- 术语首次出现处给直觉解释，后文可直接使用；不超前使用未教术语（出现则一句话解释）。
