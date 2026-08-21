"""在真实语料上训练 BPE 词表并保存（Week 4 / Week 9 使用）。

用法（GPU 服务器上）：
    python scripts/train_tokenizer.py \
        --input data/TinyStoriesV2-GPT4-train.txt \
        --vocab-size 2000 --max-chars 5000000 \
        --out data/tokenizer_tinystories.pkl

--max-chars 限制读入的字符数（教学规模：5MB 子样本足够训出像样的词表）。
产物是一个 pickle：{"vocab": {id: bytes}, "merges": [(bytes, bytes)], "special_tokens": [...]}
"""

import argparse
import pickle
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import importlib
import os

IMPL = os.environ.get("IMPL", "reference")
bpe = importlib.import_module(f"{IMPL}.bpe")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--vocab-size", type=int, default=2000)
    p.add_argument("--max-chars", type=int, default=5_000_000)
    p.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        text = f.read(args.max_chars)
    print(f"读入 {len(text)} 字符，开始训练 BPE（目标词表 {args.vocab_size}）...")
    vocab, merges = bpe.train_bpe(text, vocab_size=args.vocab_size,
                                  special_tokens=args.special_tokens)
    print(f"完成：{len(vocab)} 个 token，{len(merges)} 条合并规则")
    with open(args.out, "wb") as f:
        pickle.dump({"vocab": vocab, "merges": merges,
                     "special_tokens": args.special_tokens}, f)
    print(f"已保存：{args.out}")


if __name__ == "__main__":
    main()
