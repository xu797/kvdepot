# vLLM 适配与验证

阶段 6 已实现可选 pybind11 绑定和 `KvDepotConnector`，连接 vLLM 0.35.0 与 C++ `HostStore`。本版限定单 GPU、单请求、同步执行的 FP16 Qwen2 场景，开启 vLLM GPU prefix cache，并让 host connector 只补充 GPU 未命中的后缀。已用 Qwen2.5-0.5B-Instruct 验证 GPU 命中优先、GPU 与 host 组合命中及 GPU 清空后的 host 回退。`baseline.py` 仍是不带 connector 的环境检查；`validate.py` 执行分层缓存集成验证。本版不据正确性测试声称推理加速。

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

为固定验证条件，脚本关闭 vLLM 自带的 prefix caching，显式使用 FlashAttention，并设置 `VLLM_USE_FLASHINFER_SAMPLER=0`。connector 集成则在 `runtime.py` 中开启 GPU prefix caching。本机默认环境曾选中 CUDA 11.8 的 `nvcc`，使 FlashInfer 采样 JIT 因不识别 `--compress-mode=size` 而失败；此基线的贪心生成不需要该采样优化。关闭它不等于所有 vLLM 功能都无需 CUDA 编译器。

工作进程使用 `spawn`，避免父进程检查 GPU 后再 `fork` 引起 CUDA 重新初始化错误。运行缓存默认写入仓库的 `.cache/vllm-integration/`，结果写入 `build/`；这两个目录都不进入 Git。

## 如何判断通过

脚本对同一 prompt 连续执行两次 `temperature=0`、最多 24 个输出 token 的生成，要求输出非空且 token ID 完全相同。失败时退出码非零；通过时输出 JSON，包含：

- `validation: "passed"` 与 `connector_enabled: false`。
- Python、vLLM、PyTorch、CUDA runtime 和 GPU 信息。
- 模型路径、引擎配置、采样配置及影响运行的显式环境设置。
- prompt token、两次生成的 token ID 和输出文本。

这不是性能基准，输出也可能因 24 token 上限而截断。本测试需真实 GPU 和本地模型，独立于 CPU CTest，不加入默认 CPU CI。

本机于 2026-12-12 在上述 RTX 3090 环境完成独立基线验证：使用 Qwen2.5-0.5B-Instruct 的 `7ae557604adf67be50417f59c2c2f167def9a775` snapshot，输入 45 个 token，两次各生成 24 个 token，ID 完全一致，进程退出码为 0。原始结果保存在 `build/vllm/baseline.json`。这里只验证执行和重复输出一致性，不评估模型回答的知识正确性。

## 构建 C++ Python 绑定

已有 vLLM 环境包含所需的 pybind11 和 pytest，无需额外下载依赖。在仓库根目录执行：

```bash
cmake -S . -B build/python -DCMAKE_BUILD_TYPE=Release \
  -DKVDEPOT_BUILD_PYTHON=ON -DKVDEPOT_ENABLE_CUDA=OFF \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/python --parallel
export PYTHONPATH="$PWD/build/python:$PWD/integrations/vllm${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python -m pytest tests/python -q
ctest --test-dir build/python --output-on-failure
```

`_kvdepot` 仅链接 CPU 核心库，不链接 PyTorch、libtorch 或 CUDA runtime。绑定保留 GIL，避免同时调用非线程安全的 `HostStore`；`put` 复制 Python bytes，`get` 返回独立 bytes，未命中返回 `None`。核心 CPU 构建仍不需要 Python 或 pybind11。

CPU CI 通过 `uv sync --locked --only-group bindings` 只安装绑定测试依赖，不下载 vLLM、PyTorch 或模型。已有 vLLM 的开发环境不要执行该精简同步命令，否则 uv 会移除不在该组中的包。

## 一键验证真实缓存复用

保持上面的 `PYTHONPATH` 设置，运行：

```bash
.venv/bin/python integrations/vllm/validate.py \
  --model /absolute/path/to/Qwen2.5-0.5B-Instruct
```

该命令串行启动、退出三个独立引擎：无 connector 的对照组、64 MiB host 缓存组、仅能容纳两个完整 KV block 的淘汰组。connector 引擎开启 GPU prefix caching，但关闭 chunked prefill 和异步调度；固定 block 为 16 token、FlashAttention、eager、`temperature=0`，每次最多生成 12 个 token。所有模型数据均从本地读取。

每组依次执行冷请求、重复请求、部分 GPU 前缀、GPU 加 host 后缀、清空 GPU 后的 host 回退、共享前缀、整块边界和全未命中请求。脚本逐一比较各组生成的 token ID，并检查 GPU 命中 token、host 恢复字节、容量上限及淘汰计数。最后输出 `validation: "passed"`。结果位于 `build/vllm/integration/`：

- `baseline.json`、`connector.json`、`eviction.json`：配置、prompt/output token、逐请求前后计数及 tensor shape/stride。
- 同名 `.log`：各引擎完整日志，失败时脚本报告对应路径。
- `summary.json`：汇总校验结果。新一轮运行首先写入 `running`，避免失败后误读上一次的成功结果。

测试设置 `verify_restores=True`：恢复前把本请求目标 block 填为 NaN，然后从 C++ host 缓存恢复，回读逐字节比较。该额外传输只用于验证，不计入 `saved_bytes`；单独计入 `verified_bytes`。这能证明结果不依赖显存中残留的原 KV。

## 适配层如何工作

建议按以下顺序阅读代码：

1. `bindings/python.cpp`：最小 CPU 字节接口、配置、key 生成和统计。
2. `integrations/vllm/kvdepot_vllm/cache.py`：完整层组的可用性、容量不足跳过，以及最后一个 prompt token 的处理。
3. `integrations/vllm/kvdepot_vllm/connector.py`：scheduler/worker hook 和 tensor 搬运。
4. `integrations/vllm/validate.py`：独立对照组、实际复用及淘汰验证。

只有 worker 创建 `HostStore` 并拥有 KV payload。scheduler 先由 vLLM 的 GPU prefix cache 查找本地命中，再把本地命中 token 数传给 connector；scheduler 持有的是 worker 回传的完整可用 host 前缀集合，绝不创建另一份 payload store 来推测命中。connector 只返回 host 前缀超出 GPU 命中的部分。worker 在每一步完成保存后，核对候选 block 的所有 layer key 是否仍在 C++ store，剔除被淘汰或缺层的块，再通过 `KVConnectorWorkerMetadata` 回传整个可用集合。

验证脚本仍使用单请求。connector 已允许一个 scheduler step 携带多个完整 prompt prefill，并为每个 prefill 分配独立 pinned staging；低优先级 CUDA stream 记录每个 layer 的 event，计算 stream 在使用对应 layer 前等待。批量请求和 HostStore 读取与 forward 的重叠尚未在 RTX 3090 上完成实测，不能仅把 `max_num_seqs` 改大后宣称获得吞吐收益。验证脚本使用 `reset_prefix_cache(reset_connector=False)` 清空 GPU 的逻辑 prefix cache，同时保留 HostStore，用来单独验证 host 回退。若恢复仍发现数据缺失或长度不对，直接使该步失败，不继续使用未初始化 KV。

保存对象是 prefill 已完成的整块 prompt KV，不保存 decode 新生成的 token，也不保存不完整尾块。查找从首块开始，遇到缺口立即停止。即便整个 prompt 都命中，也至少留一个 token 计算 logits：48 token、block=16 的整块 prompt 最多复用 32 token；53 token 的 prompt 最多复用 48 token。

vLLM 0.35.0 的每层逻辑 view 是 `[B, H, N, 2D]`。实测物理布局为 `LBNHC`，shape `[38656, 2, 16, 128]`，stride `[4096, 128, 256, 1]`，不能把每个逻辑 view 误当成连续内存。保存通过 `tensor[block_id].cpu().contiguous()` 规范化为逻辑 `[H,N,2D]`，放入可复用的 pinned staging，再以 NumPy buffer 交给 C++。恢复时 C++ 批量接口直接将所有 block/layer payload 写入一个 pinned staging 的 NumPy 视图，避免创建每个 payload 的临时 Python bytes 或 C++ 快照，并将 Python/C++ 调用次数从每层每块一次降到每个 prefill 一次；之后按 layer 检测相邻 GPU block ID，将连续 block 合并为单次 H2D 拷贝，再写入原 stride 的 GPU view。层名排序在一次引擎生命周期内固定，并纳入模型命名空间。

HostStore 保存时为每个 block 分配一个连续 backing slab，包含该 block 的全部 layer；索引为各 layer payload 保存偏移，容量仍按 payload 字节计。同一 block 的 layer 作为一个 eviction group，删除或淘汰该 block 时一起释放。RTX 3090 对照测量显示这种布局降低了 population 保存时间，但没有降低 Host 命中读取时间；具体指标见[性能优化分析报告](vllm-performance-report.md)。

CUDA 搬运由当前 PyTorch runtime 执行，保存方向在 forward 后按批次复制并显式同步；恢复方向使用低优先级 CUDA stream，并为每个 layer 记录 event，attention 进入该 layer 前通过 `wait_for_layer_load` 等待。这样第一版无需把阶段 4 的 CUDA 12.8 `CudaTransfer` 与 PyTorch CUDA 13.0 runtime 混合链接。传输仍受单请求调度限制，尚未证明能与真实 forward 有效重叠；扩大并发前需要重新设计 staging 生命周期和调度预留。

connector 的 `capacity_bytes` 必须是正整数，因为 key 配置要求有效的正容量；底层独立 `HostStore` 仍允许零容量。容量只限制 C++ 常驻 payload，不包括 key、scheduler 清单、Python 对象和临时传输副本。一个完整 block 的全部层超过容量时跳过保存。C++ 仍按单层 key 执行 LRU，可能留下缺层 block；这些残留占用容量，但不会被报告为可复用。统计中的 lookup 包含可用性核对，不能直接等同于用户请求数。

## 手动启用 connector

使用 `kvdepot_vllm.runtime.prepare_runtime()` 和 `engine_config(model_path)` 获取上述运行设置，然后向 `LLM` 配置增加：

```python
config["kv_transfer_config"] = {
    "kv_connector": "KvDepotConnector",
    "kv_connector_module_path": "kvdepot_vllm.connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "capacity_bytes": 64 * 1024 * 1024,
        "verify_restores": False,
    },
}
```

不支持多 GPU、异步调度、chunked prefill、抢占恢复、混合/滑窗 attention、量化 KV、LoRA、推测解码、多模态、prompt embedding、cache salt、prompt logprobs 或请求级 KV 传输参数；遇到相应配置或请求会报错。单 worker 下的多个完整 prefill 已接入，但批量 overlap 仍属实验路径，尚未形成性能结论。GPU prefix cache 是 vLLM 管理的第一层，host cache 是 connector 管理的第二层；当前 host cache 仅在本引擎 worker 生命周期内存在，不跨进程共享、不落盘。诊断 RPC 扩展仅供验证脚本读取计数，不是服务接口。

## 本机集成结果

2026-12-13，RTX 3090、vLLM 0.35.0、PyTorch 2.14.0+cu130、上述本地 Qwen2.5 snapshot：

| 场景 | prompt token | GPU 命中 | host 补充 | 保存字节 | 恢复字节 | 输出一致 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 冷请求 | 53 | 0 | 0 | 589824 | 0 | 是 |
| 重复请求 | 53 | 48 | 0 | 0 | 0 | 是 |
| 部分前缀预热 | 17 | 0 | 16 | 0 | 196608 | 是 |
| GPU 加 host 后缀 | 53 | 16 | 32 | 0 | 393216 | 是 |
| 清空 GPU 后 host 回退 | 53 | 0 | 48 | 0 | 589824 | 是 |
| 共享前缀 | 53 | 0 | 32 | 196608 | 393216 | 是 |
| 整块边界 | 48 | 32 | 0 | 0 | 0 | 是 |
| 全未命中 | 53 | 0 | 0 | 589824 | 0 | 是 |

每个 token 的全层 KV 为 `24 × 2 × 2 × 64 × 2 = 12288` 字节。小容量组设为 393216 字节，只能放两个全层 block；host 层发生淘汰时不会恢复不完整前缀，所有输出仍与无 connector 对照一致。整块边界请求有 48 个 prompt token，但只复用前 32 个 GPU token；最后一个完整 block 仍需重新计算，以取得生成下一个 token 所需的 logits。机器可读结果和完整日志保存在 `build/vllm/integration/`。绑定 CPU 测试覆盖 bytes 所有权、缺层淘汰、容量不足/零容量、前缀身份和整块边界。
