"""统一重新生成所有配图：按文件名顺序运行 figures/ 下的每个 gen_*.py。

用法：python3 figures/gen_all.py          （在 Mac 本地跑，不需要 GPU）
单个脚本也可以独立运行：python3 figures/gen_w01d1_broadcast.py
"""

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def main():
    scripts = sorted(p for p in HERE.glob("gen_*.py") if p.name != "gen_all.py")
    print(f"发现 {len(scripts)} 个生图脚本")
    failures = []
    for script in scripts:
        print(f"→ {script.name}")
        result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        if result.returncode != 0:
            failures.append(script.name)
            print(f"  ❌ 失败：\n{result.stderr[-2000:]}")
        else:
            for line in result.stdout.strip().splitlines():
                print(f"  {line}")
    if failures:
        print(f"\n❌ {len(failures)} 个脚本失败：{failures}")
        sys.exit(1)
    print(f"\n✅ 全部 {len(scripts)} 张图已生成到 figures/out/")


if __name__ == "__main__":
    main()
