.PHONY: setup test check figures book sync gpu-test gpu-check

setup:
	pip install -r requirements.txt

# 跑你战场上的测试（一开始全是红：TODO 未实现，正常的）
test:
	pytest tests

# 跑参考答案的测试（应该全绿）
check:
	IMPL=reference pytest tests

# 重新生成所有配图（在 Mac 本地跑，只需要 matplotlib + numpy）
figures:
	python3 figures/gen_all.py

# 构建 mdBook
book:
	mdbook build

# 把整个项目同步到 GPU 服务器
sync:
	bash scripts/sync_to_gpu.sh

# 在 GPU 服务器上跑你的实现（用法：make gpu-test K=w01）
gpu-test:
	bash scripts/gpu_pytest.sh "$(K)"

# 在 GPU 服务器上跑参考答案（应该全绿）
gpu-check:
	bash scripts/gpu_pytest.sh "$(K)" reference
