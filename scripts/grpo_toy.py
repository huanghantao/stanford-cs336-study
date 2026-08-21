"""Week 18 配套实验：一个真正能跑的迷你 GRPO（学会回答"1+1=2"）。

把"模型"简化成一个可学习的回答分布（10 个候选答案的 logits），
每轮：采 G 个回答 → 规则打分（答对 1 分，答错 0 分）→ 组内归一化优势
→ GRPO 损失（裁剪目标 + KL 到初始分布）→ 更新。
几十轮后，模型应把概率集中到正确答案上。

在 GPU 服务器上运行：
    cd /root/stanford-cs336-study && /root/miniconda3/bin/python scripts/grpo_toy.py
"""

import importlib
import os
import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

IMPL = os.environ.get("IMPL", "reference")
grpo = importlib.import_module(f"{IMPL}.grpo")

# 10 个候选回答，只有 id=2（"2"）是对的
ANSWERS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
CORRECT = 2
G = 8          # 每个问题采 8 个回答
STEPS = 200
BETA = 0.02    # KL 约束强度
CLIP = 0.2
LR = 0.5

torch.manual_seed(0)
logits = torch.zeros(len(ANSWERS), requires_grad=True)   # 可学习策略
ref_logits = logits.detach().clone()                      # 参考策略（初始分布）
opt = torch.optim.SGD([logits], lr=LR)

print(f"初始 P(答对) = {torch.softmax(logits, -1)[CORRECT].item():.4f}")
for step in range(STEPS):
    with torch.no_grad():
        old_logits = logits.detach().clone()
        old_probs = torch.softmax(old_logits, -1)
        # 采 G 个回答
        samples = torch.multinomial(old_probs, G, replacement=True)
        rewards = (samples == CORRECT).float()
        advantages = grpo.compute_group_advantages(rewards.unsqueeze(0)).squeeze(0)
        old_lp = old_logits.log_softmax(-1)[samples]
        ref_lp = ref_logits.log_softmax(-1)[samples]
    new_lp = logits.log_softmax(-1)[samples]
    loss = grpo.grpo_loss(new_lp, old_lp, ref_lp, advantages, clip_eps=CLIP, beta=BETA)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 10 == 0 or step == STEPS - 1:
        p_correct = torch.softmax(logits.detach(), -1)[CORRECT].item()
        print(f"step {step:3d} | loss {loss.item():+.4f} | P(答对) {p_correct:.4f} "
              f"| 组平均奖励 {rewards.mean().item():.3f}")

final = torch.softmax(logits.detach(), -1)
print(f"最终分布：{ {ANSWERS[i]: round(final[i].item(), 3) for i in range(len(ANSWERS)) if final[i] > 0.01} }")
assert final[CORRECT].item() > 0.9, "GRPO 后正确答案概率应超过 0.9"
print("✅ 迷你 GRPO 实验通过：模型学会回答 1+1=2")
