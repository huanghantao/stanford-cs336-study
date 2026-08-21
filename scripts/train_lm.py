"""训练脚本：把 Week 5-8 的零件组装成一个真实的小 LM 训练循环。

用法（在 GPU 服务器上）：
    IMPL=reference python scripts/train_lm.py \
        --data data/tokens.npy --vocab-size 300 --steps 500 \
        --d-model 128 --num-layers 2 --num-heads 4 --d-ff 320 \
        --batch-size 32 --context-length 64 --lr 3e-3 \
        --checkpoint-out ckpt.pt

默认跑参考答案；IMPL=llmlab 跑你自己的实现。
"""

import argparse
import importlib
import os
import sys
import pathlib
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

IMPL = os.environ.get("IMPL", "reference")
transformer = importlib.import_module(f"{IMPL}.transformer")
training = importlib.import_module(f"{IMPL}.training")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="一维 token id 的 .npy 文件")
    p.add_argument("--vocab-size", type=int, required=True)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=320)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--context-length", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--min-lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--checkpoint-out", type=str, default="")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(args.data, mmap_mode="r")
    print(f"数据 {len(data)} tokens | 设备 {device} | 实现 {IMPL}")

    model = transformer.TransformerLM(
        vocab_size=args.vocab_size, d_model=args.d_model, num_layers=args.num_layers,
        num_heads=args.num_heads, d_ff=args.d_ff, max_seq_len=args.max_seq_len,
    ).to(device)
    n_params = transformer.num_parameters(model)
    print(f"模型参数：{n_params / 1e6:.2f}M")

    opt = training.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    gen = torch.Generator().manual_seed(args.seed)

    t0 = time.time()
    losses = []
    for step in range(args.steps):
        lr = training.cosine_lr_schedule(step, args.lr, args.min_lr, args.warmup, args.steps)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = training.get_batch(data, args.batch_size, args.context_length,
                                  device=device, generator=gen)
        logits = model(x)
        loss = training.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        grad_norm = training.gradient_clipping(model.parameters(), args.clip)
        opt.step()
        losses.append(loss.item())
        if step % args.log_every == 0 or step == args.steps - 1:
            print(f"step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e} | "
                  f"grad_norm {grad_norm:.2f} | {time.time() - t0:.1f}s")

    if args.checkpoint_out:
        training.save_checkpoint(model, opt, args.steps, args.checkpoint_out)
        print(f"已保存存档：{args.checkpoint_out}")
    print(f"最终 loss（末 50 步平均）：{np.mean(losses[-50:]):.4f}")


if __name__ == "__main__":
    main()
