# vLLM 环境与推理基线

阶段 6 首先验证真实模型能在固定版本的 vLLM 中运行，再接入 C++ 缓存。当前脚本没有启用 kvdepot connector；重复生成一致只能证明基线可运行，不能证明 host KV 复用或推理加速。

## 独立环境

使用 Linux x86_64、Python 3.11 和 uv。仓库通过 `pyproject.toml` 的可选依赖组固定 vLLM 0.35.0，并通过 `uv.lock` 固定传递依赖。无需下载 vLLM 源码，也不修改系统 Python。

在仓库根目录安装：

```bash
UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2 \
uv sync --locked --group vllm --cache-dir .cache/uv
```

下载超时时可以重试同一命令，已完成的缓存会复用。如果报错为连接超时，需要检查终端的网络或代理；不要先清空缓存。依赖体积较大，应预留下载缓存及安装所需的磁盘空间。

检查安装和 GPU：

```bash
.venv/bin/python - <<'PY'
import importlib.metadata
import torch

print("vLLM:", importlib.metadata.version("vllm"))
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

本机安装结果为 vLLM 0.35.0、PyTorch 2.14.0+cu130、CUDA runtime 13.0，GPU 为 RTX 3090，驱动为 580.178.04。Python wheel 使用的 CUDA runtime 与 `/usr/local/cuda` 指向的 Toolkit 是不同概念；本机 Toolkit 12.8 不会把 PyTorch wheel 自动切换到 CUDA 12.8。后续 C++ CUDA 扩展仍需单独验证编译、链接及同进程加载。

## 运行基线

准备完整的本地 `Qwen2.5-0.5B-Instruct` 模型目录，包含配置、权重和 tokenizer 文件。脚本使用离线模式，不自动下载模型。将下面路径替换为自己的模型目录：

```bash
.venv/bin/python integrations/vllm/baseline.py \
  --model /absolute/path/to/Qwen2.5-0.5B-Instruct \
  --output build/vllm/baseline.json
```

脚本使用 FP16、单 GPU、单请求、最大上下文 512、显存利用率配置 0.35 和 eager 模式。显存利用率是 vLLM 的预算配置，不能理解为进程实际占用始终等于显存的 35%。

为固定验证条件，脚本关闭 vLLM 自带的 prefix caching，显式使用 FlashAttention，并设置 `VLLM_USE_FLASHINFER_SAMPLER=0`。本机默认环境曾选中 CUDA 11.8 的 `nvcc`，使 FlashInfer 采样 JIT 因不识别 `--compress-mode=size` 而失败；此基线的贪心生成不需要该采样优化。关闭它不等于所有 vLLM 功能都无需 CUDA 编译器。

工作进程使用 `spawn`，避免父进程检查 GPU 后再 `fork` 引起 CUDA 重新初始化错误。运行缓存默认写入仓库的 `.cache/vllm-integration/`，结果写入 `build/`；这两个目录都不进入 Git。

## 如何判断通过

脚本对同一 prompt 连续执行两次 `temperature=0`、最多 24 个输出 token 的生成，要求输出非空且 token ID 完全相同。失败时退出码非零；通过时输出 JSON，包含：

- `validation: "passed"` 与 `connector_enabled: false`。
- Python、vLLM、PyTorch、CUDA runtime 和 GPU 信息。
- 模型路径、引擎配置、采样配置及影响运行的显式环境设置。
- prompt token、两次生成的 token ID 和输出文本。

这不是性能基准，输出也可能因 24 token 上限而截断。本测试需真实 GPU 和本地模型，独立于 CPU CTest，不加入默认 CPU CI。

本机于 2026-12-12 在上述 RTX 3090 环境完成验证：使用 Qwen2.5-0.5B-Instruct 的 `7ae557604adf67be50417f59c2c2f167def9a775` snapshot，输入 45 个 token，两次各生成 24 个 token，ID 完全一致，进程退出码为 0。原始结果保存在 `build/vllm/baseline.json`。这里只验证执行和重复输出一致性，不评估模型回答的知识正确性。

## 后续适配验收

1. 提供可选 C++ Python binding，保持核心库不依赖 vLLM。
2. 明确 attention KV tensor 的形状、stride、block 映射和同步边界。
3. 实现固定版本的外部 KV connector，并处理 scheduler 与 worker 之间的缓存可用性信息；不能把两个独立的 HostStore 当成共享缓存。
4. 在内部 prefix caching 关闭的情况下，记录实际保存、恢复字节数，验证重复和共享前缀请求的输出 token 与基线一致，再测量耗时。

完成上述缓存复用验证后，才将阶段 6 标记为完成。
