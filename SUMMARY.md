# Summary

[课程介绍](README.md)

# 第一部分：地基

# Week 1：PyTorch 启蒙——从 numpy 到会"自己求导"的张量

- [本周导读](learning-guide/week01/README.md)
- [第 0 章：总览——从大语言模型倒推的学习路线](learning-guide/week01/00-总览-从大语言模型倒推的学习路线.md)
- [第 1 章：环境搭建——Mac 写代码，GPU 跑测试](learning-guide/week01/01-环境搭建-Mac写代码GPU跑测试.md)
- [第 2 章：张量是什么——从 numpy 到 torch](learning-guide/week01/02-张量是什么-从numpy到torch.md)
- [第 3 章：张量运算与广播](learning-guide/week01/03-张量运算与广播.md)
- [第 4 章：自动求导——会自己算梯度的张量](learning-guide/week01/04-自动求导-会自己算梯度的张量.md)
- [第 5 章：动手实战——torch_basics 全绿](learning-guide/week01/05-动手实战-torch_basics全绿.md)

# Week 2：第一个 PyTorch 神经网络——nn.Module 与训练循环

- [本周导读](learning-guide/week02/README.md)
- [第 1 章：从 numpy 到 nn.Module——重写两层网络](learning-guide/week02/01-从numpy到nnModule-重写两层网络.md)
- [第 2 章：损失函数与优化器](learning-guide/week02/02-损失函数与优化器.md)
- [第 3 章：训练循环五部曲](learning-guide/week02/03-训练循环五部曲.md)
- [第 4 章：动手实战——XOR 与批次训练](learning-guide/week02/04-动手实战-XOR与批次训练.md)
- [第 5 章：AI 联系——这条训练循环就是一切](learning-guide/week02/05-AI联系-这条训练循环就是一切.md)

# 第二部分：A1 基础——从零造一个 GPT

# Week 3：文本怎么变成数字——Unicode、字节与 BPE 原理

- [本周导读](learning-guide/week03/README.md)
- [第 1 章：计算机怎么存文字——Unicode 与 UTF-8](learning-guide/week03/01-计算机怎么存文字-Unicode与UTF8.md)
- [第 2 章：为什么需要 token——词表大小的权衡](learning-guide/week03/02-为什么需要token-词表大小的权衡.md)
- [第 3 章：BPE 算法原理——不断合并最常见的一对](learning-guide/week03/03-BPE算法原理-不断合并最常见的一对.md)
- [第 4 章：动手实战——玩具版 BPE](learning-guide/week03/04-动手实战-玩具版BPE.md)

# Week 4：手写 BPE 分词器

- [本周导读](learning-guide/week04/README.md)
- [第 1 章：预分词与特殊 token](learning-guide/week04/01-预分词与特殊token.md)
- [第 2 章：高效 BPE 训练——词频表与增量更新](learning-guide/week04/02-高效BPE训练-词频表与增量更新.md)
- [第 3 章：编码与解码——encode 和 decode](learning-guide/week04/03-编码与解码-encode和decode.md)
- [第 4 章：动手实战——在真实语料上训练词表](learning-guide/week04/04-动手实战-在真实语料上训练词表.md)

# Week 5：Transformer 部件（上）——线性层、嵌入、归一化

- [本周导读](learning-guide/week05/README.md)
- [第 1 章：Linear——不带偏置的线性变换](learning-guide/week05/01-Linear-不带偏置的线性变换.md)
- [第 2 章：Embedding——查表得到坐标](learning-guide/week05/02-Embedding-查表得到坐标.md)
- [第 3 章：RMSNorm——统一尺子](learning-guide/week05/03-RMSNorm-统一尺子.md)
- [第 4 章：SwiGLU——带门的前馈网络](learning-guide/week05/04-SwiGLU-带门的前馈网络.md)

# Week 6：Transformer 部件（下）——注意力与位置编码

- [本周导读](learning-guide/week06/README.md)
- [第 1 章：数值稳定的 softmax](learning-guide/week06/01-数值稳定的softmax.md)
- [第 2 章：缩放点积注意力（工业版）](learning-guide/week06/02-缩放点积注意力-工业版.md)
- [第 3 章：因果掩码——不许偷看未来](learning-guide/week06/03-因果掩码-不许偷看未来.md)
- [第 4 章：真实 RoPE——多维多频率](learning-guide/week06/04-真实RoPE-多维多频率.md)

# Week 7：组装 Transformer——你的第一个 GPT

- [本周导读](learning-guide/week07/README.md)
- [第 1 章：多头注意力](learning-guide/week07/01-多头注意力.md)
- [第 2 章：TransformerBlock——残差与 pre-norm](learning-guide/week07/02-TransformerBlock-残差与prenorm.md)
- [第 3 章：完整 LM——从 token 到 logits](learning-guide/week07/03-完整LM-从token到logits.md)
- [第 4 章：数数参数](learning-guide/week07/04-数数参数.md)

# Week 8：训练——交叉熵、AdamW 与训练循环

- [本周导读](learning-guide/week08/README.md)
- [第 1 章：交叉熵损失——概率与信息量现讲](learning-guide/week08/01-交叉熵损失-概率与信息量现讲.md)
- [第 2 章：AdamW 从零实现——动量与二阶矩](learning-guide/week08/02-AdamW从零实现-动量与二阶矩.md)
- [第 3 章：学习率曲线与梯度裁剪](learning-guide/week08/03-学习率曲线与梯度裁剪.md)
- [第 4 章：数据加载——memmap 与 get_batch](learning-guide/week08/04-数据加载-memmap与get_batch.md)
- [第 5 章：训练循环与存档](learning-guide/week08/05-训练循环与存档.md)

# Week 9：生成与评估——让模型讲故事

- [本周导读](learning-guide/week09/README.md)
- [第 1 章：自回归生成](learning-guide/week09/01-自回归生成.md)
- [第 2 章：采样策略——温度与 top-p](learning-guide/week09/02-采样策略-温度与topp.md)
- [第 3 章：困惑度评估](learning-guide/week09/03-困惑度评估.md)
- [第 4 章：大作业——在 TinyStories 上训练讲故事](learning-guide/week09/04-大作业-在TinyStories上训练讲故事.md)

# 第三部分：A2 系统——让训练又快又省

# Week 10：GPU 思维与性能剖析

- [本周导读](learning-guide/week10/README.md)
- [第 1 章：为什么 GPU 适合矩阵乘](learning-guide/week10/01-为什么GPU适合矩阵乘.md)
- [第 2 章：FLOPs 与显存——给训练算账](learning-guide/week10/02-FLOPs与显存-给训练算账.md)
- [第 3 章：性能剖析——找到瓶颈](learning-guide/week10/03-性能剖析-找到瓶颈.md)
- [第 4 章：混合精度训练](learning-guide/week10/04-混合精度训练.md)

# Week 11：Triton 入门——用 Python 写 GPU kernel

- [本周导读](learning-guide/week11/README.md)
- [第 1 章：CUDA 编程模型启蒙](learning-guide/week11/01-CUDA编程模型启蒙.md)
- [第 2 章：第一个 kernel——vector add](learning-guide/week11/02-第一个kernel-vector-add.md)
- [第 3 章：第二个 kernel——按行 softmax](learning-guide/week11/03-第二个kernel-按行softmax.md)
- [第 4 章：性能对比与调试](learning-guide/week11/04-性能对比与调试.md)

# Week 12：FlashAttention——注意力也可以省内存

- [本周导读](learning-guide/week12/README.md)
- [第 1 章：朴素注意力的瓶颈](learning-guide/week12/01-朴素注意力的瓶颈.md)
- [第 2 章：在线 softmax](learning-guide/week12/02-在线softmax.md)
- [第 3 章：PyTorch 分块版 Flash](learning-guide/week12/03-PyTorch分块版Flash.md)
- [第 4 章：Triton 版 FlashAttention](learning-guide/week12/04-Triton版FlashAttention.md)

# Week 13：分布式训练——多张卡一起干活

- [本周导读](learning-guide/week13/README.md)
- [第 1 章：为什么需要分布式](learning-guide/week13/01-为什么需要分布式.md)
- [第 2 章：all-reduce——把大家的梯度加起来](learning-guide/week13/02-all-reduce-把大家的梯度加起来.md)
- [第 3 章：手写 mini-DDP](learning-guide/week13/03-手写mini-DDP.md)
- [第 4 章：大模型时代的并行策略](learning-guide/week13/04-大模型时代的并行策略.md)

# 第四部分：A3 规模法则

# Week 14：Scaling Laws——用曲线预测大模型的表现

- [本周导读](learning-guide/week14/README.md)
- [第 1 章：loss 曲线怎么读](learning-guide/week14/01-loss曲线怎么读.md)
- [第 2 章：超参扫描实战](learning-guide/week14/02-超参扫描实战.md)
- [第 3 章：IsoFLOP 分析](learning-guide/week14/03-IsoFLOP分析.md)
- [第 4 章：幂律拟合与外推](learning-guide/week14/04-幂律拟合与外推.md)

# 第五部分：A4 数据

# Week 15：数据决定上限

- [本周导读](learning-guide/week15/README.md)
- [第 1 章：从网页到文本](learning-guide/week15/01-从网页到文本.md)
- [第 2 章：质量过滤与有害过滤](learning-guide/week15/02-质量过滤与有害过滤.md)
- [第 3 章：去重——MinHash 与 LSH](learning-guide/week15/03-去重-MinHash与LSH.md)
- [第 4 章：去污染——别偷看考题](learning-guide/week15/04-去污染-别偷看考题.md)

# 第六部分：A5 对齐

# Week 16：指令微调 SFT——从"补全机器"到"助手"

- [本周导读](learning-guide/week16/README.md)
- [第 1 章：预训练 vs 微调](learning-guide/week16/01-预训练vs微调.md)
- [第 2 章：指令数据与 loss mask](learning-guide/week16/02-指令数据与loss-mask.md)
- [第 3 章：动手实战——SFT 小模型](learning-guide/week16/03-动手实战-SFT小模型.md)
- [第 4 章：评估与常见坑](learning-guide/week16/04-评估与常见坑.md)

# Week 17：RL 启蒙——奖励、策略与梯度

- [本周导读](learning-guide/week17/README.md)
- [第 1 章：从监督学习到强化学习](learning-guide/week17/01-从监督学习到强化学习.md)
- [第 2 章：策略梯度直觉](learning-guide/week17/02-策略梯度直觉.md)
- [第 3 章：KL 散度——别跑太远](learning-guide/week17/03-KL散度-别跑太远.md)
- [第 4 章：PPO 与 clip 思想](learning-guide/week17/04-PPO与clip思想.md)

# Week 18：GRPO 实战——让模型更会做题

- [本周导读](learning-guide/week18/README.md)
- [第 1 章：GRPO 原理——组内相对比较](learning-guide/week18/01-GRPO原理-组内相对比较.md)
- [第 2 章：GRPO 实现](learning-guide/week18/02-GRPO实现.md)
- [第 3 章：动手实战——让模型更会做题](learning-guide/week18/03-动手实战-让模型更会做题.md)
- [第 4 章：结业总结——回望 18 周](learning-guide/week18/04-结业总结-回望18周.md)
