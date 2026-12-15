# vLLM 性能测量

完整的优化历程、指标对比和瓶颈分析见[性能优化分析报告](vllm-performance-report.md)。

正确性验证和性能测量分开进行。`validate.py` 默认开启逐字节恢复校验，适合发现错误；`benchmark.py` 默认关闭恢复校验，测量当前同步实现的请求开销。对长 prompt 的恢复布局做正确性检查时，可以给基准加 `--verify-restores`；该模式会在 GPU 上比对恢复前后的每个 KV 字节，会明显增加耗时，结果只用于验证。

## 测量命令

先构建绑定并设置模块路径：

```bash
cmake -S . -B build/python -DCMAKE_BUILD_TYPE=Release \
  -DKVDEPOT_BUILD_PYTHON=ON -DKVDEPOT_ENABLE_CUDA=OFF \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/python --parallel
export PYTHONPATH="$PWD/build/python:$PWD/integrations/vllm${PYTHONPATH:+:$PYTHONPATH}"
```

使用本地 Qwen2.5-0.5B-Instruct 运行 5 次重复：

```bash
.venv/bin/python integrations/vllm/benchmark.py \
  --model /absolute/path/to/Qwen2.5-0.5B-Instruct \
  --prompt-tokens 53 --repeats 5
```

结果写入 `build/vllm/benchmark/summary.json`，每个引擎的完整日志写入同目录的 `.log` 文件。`--repeats` 至少为 2；正式比较建议使用 10～30 次，并在同一机器、同一提交和相同系统负载下运行。

例如对长 prompt 做两次逐字节恢复检查：

```bash
.venv/bin/python integrations/vllm/benchmark.py \
  --model /absolute/path/to/Qwen2.5-0.5B-Instruct \
  --prompt-tokens 2048 --repeats 2 --verify-restores \
  --output-dir build/vllm/verify-2048
```

这组运行会将 `performance_measurement` 标记为 false。用来比较时延的正式运行不要传 `--verify-restores`。

## 四类时间

脚本串行启动一个冷算基线引擎和一个分层缓存引擎。模型加载、CUDA 初始化、KV cache 分配、首次 warmup 和 GPU prefix cache 重置都在计时外。

| 场景 | GPU 层 | Host 层 | 目的 |
| --- | --- | --- | --- |
| `cold_recompute` | 关闭 | 无 | 重新计算完整 prompt 的参考时间 |
| `gpu_hit` | 预热后命中 | 无 | 测量 vLLM 本地 GPU prefix cache |
| `host_hit` | 每个样本前清空 | 恢复完整前缀 | 测量 host 命中和 GPU 恢复 |
| `gpu_plus_host` | 先预热 16 token | 恢复后 32 token | 测量两层组合 |

每个请求使用固定 53 token prompt、FP16、`max_tokens=1` 和贪心采样。每个样本前的准备工作不计入请求 wall time；样本本身只计 `llm.generate` 的 Python wall time。结果包含最小值、中位数、P90、最大值和均值。vLLM 0.35.0 的 `RequestOutput.metrics` 在当前离线 API 中可能为空，因此 `vllm_ttft_metrics` 为空时是正常现象；`one_token_request_wall_time` 是实际可比较的端到端单请求时间。

connector 还报告 `load_prepare_enqueue_wall_ms`，它覆盖 HostStore 查找、CPU staging 和提交异步 H2D 操作；实际 GPU 拷贝与等待发生在 layer event 上，不计入这个 CPU wall 字段。这个准备时间是请求时间的一部分，不能再与 wall time 相加。`host_restored_bytes` 和 `gpu_cached_tokens` 用来确认样本真的走了预期缓存层。

`load_phases_ms` 进一步拆分恢复阶段：`key_build` 是 block key 构造，`host_copy` 是 HostStore 查找和写入 pinned staging，`h2d_enqueue` 是 CPU 侧提交 H2D，`h2d_device` 是 CUDA event 测得的设备执行时间。各项是累计值，覆盖该场景的全部重复请求。

## 批量对照

使用 `batch_benchmark.py` 对比冷算、vLLM 原生 GPU prefix 命中、connector GPU 命中和 Host 命中。脚本会按所有不同的完整 prompt block 计算 HostStore 容量；每个样本都会检查输出 token、GPU 命中 token 和 Host 恢复字节。`max_prefills_per_step` 与 `prefill_requests` 用来确认 connector 实际收到批量 prefill。

```bash
.venv/bin/python integrations/vllm/batch_benchmark.py \
  --model /absolute/path/to/Qwen2.5-0.5B-Instruct \
  --batch-size 4 --prompt-tokens 512 --repeats 20 \
  --output-dir build/vllm/batch-benchmark-b4
```

每个 batch member 默认使用独立 prompt 前缀，以测每个请求都需要 Host 恢复的上界。用 `--shared-prefix-tokens 128` 可构造共享 128 token 前缀的请求组。`--verify-restores` 会强制每个 Host 命中逐字节 GPU 校验，适合正确性检查，不用于性能测量。该脚本当前关闭 async scheduling 和 chunked prefill；批量调用通过不代表 H2D 已经和另一个请求的 forward 重叠。

首次填充缓存的请求单独报告在 `population` 中，包含保存字节、请求 wall time 和 connector `wait_for_save` 累计时间。它与后续命中样本分开，因为填充请求需要完整计算 prompt 并执行 D2H 保存。

## 本机初始结果

2026-12-13 在 RTX 3090、vLLM 0.35.0、Qwen2.5-0.5B-Instruct 上运行 5 次，单请求 wall time 中位数如下：

| 场景 | 中位数 ms | P90 ms | Host 恢复字节 |
| --- | ---: | ---: | ---: |
| 冷算基线 | 15.77 | 16.16 | 0 |
| GPU 命中 | 16.39 | 16.91 | 0 |
| Host 命中 | 19.34 | 19.83 | 2,949,120 |
| GPU + Host | 17.66 | 18.19 | 1,966,080 |

这组结果没有显示加速：53 token 的 prompt 太短，当前 Python bytes、同步和 CPU/GPU 拷贝成本高于省下的计算。它的价值是建立了测量口径，并证明 host 计时确实发生了预期字节恢复。不能把这组数字外推到长上下文或并发服务。

随后使用同一模型、同一 GPU 和每档 5 次重复测量了更长 prompt。中位数如下：

| prompt token | 冷算 ms | GPU 命中 ms | Host 命中 ms | GPU + Host ms |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 15.88 | 20.63 | 32.24 | 32.38 |
| 512 | 17.28 | 28.90 | 55.49 | 54.21 |
| 1024 | 21.50 | 43.13 | 96.30 | 94.97 |
| 2048 | 38.35 | 79.96 | 194.96 | 192.05 |

当前四档都没有得到延迟收益，Host 命中随恢复字节数增长而明显变慢。GPU 命中也没有低于冷算，说明这组 `enforce_eager=True`、单请求、单 token 输出的实验还混入了 vLLM prefix-cache 调度和请求管理开销，不能只用它判断 GPU kernel 本身是否更快。结论是：当前同步 Python/CPU bytes 路径尚未达到可用于加速的状态，下一步应先做内部阶段计时和传输优化。

随后加入了 C++ buffer 接口和复用 pinned host staging。以 512 token prompt 的 5 次测量为例，冷算中位数为 15.29 ms，Host 命中为 51.37 ms；优化前同一组历史结果约为 17.28 ms 和 55.49 ms。connector 内部恢复累计时间从约 131 ms 降到 108 ms（每次约 26 ms 降到 22 ms）。再加入低优先级 CUDA stream 和按 layer event 等待后，冷算中位数为 15.30 ms，Host 命中为 51.58 ms，GPU+Host 为 50.73 ms；本组没有进一步降低端到端延迟。批量 C++ buffer 接口把 HostStore 访问合并为每个 prefill 一次 Python/C++ 调用，直接写入 pinned staging；随后将传输目标合并成单个连续 buffer，减少每个 block/layer 创建 NumPy 视图的开销。RTX 3090 上连续 buffer 版本的冷算中位数为 15.36 ms，Host 命中为 49.31 ms，GPU+Host 为 48.46 ms；Host 命中恢复准备时间累计 98.98 ms/5 次，约 19.80 ms/次。进一步发现 H2D 是主要瓶颈：原先每个 layer/block 单独提交约 744 次拷贝，设备时间约 75 ms。按 layer 合并连续 GPU block 后，512 token、5 次测量的冷算中位数为 15.40 ms，Host 命中为 35.22 ms，GPU+Host 为 35.15 ms；恢复准备时间为 28.80 ms/5 次，其中 HostStore CPU 拷贝 21.82 ms、H2D 提交 4.68 ms、H2D 设备执行 4.42 ms。最后将 HostStore 内存索引改为快速混合哈希，同时保留可复现的 `stable_block_hash` 接口；碰撞后仍比较完整 key。RTX 3090 上该版本 Host 命中中位数降到 25.81 ms，恢复准备时间 16.44 ms/5 次，其中 HostStore CPU 拷贝 10.01 ms、H2D 提交 4.51 ms、H2D 设备执行 4.20 ms。进一步只抽样长前缀中的固定位置参与内存索引哈希，同时保留完整前缀比较；Host 命中中位数降到 23.95 ms，恢复准备时间 16.05 ms/5 次，其中 HostStore CPU 拷贝 9.24 ms。最后将 payload 到 staging 的逐字节拷贝明确使用 `memcpy`；本轮 Host 命中中位数为 23.06 ms，HostStore CPU 查找与拷贝累计为 7.23 ms/5 次，恢复准备时间为 13.72 ms/5 次。该结果略慢于 15.43 ms 的冷算；connector 和 eviction 正确性验证均通过。后续应继续减少 HostStore 内部数据访问开销，并在多请求场景验证传输与 forward 重叠。

## 下一轮实验

改变 prompt 长度，例如 256、512、1024 和 2048 token；每个长度都固定 block 大小和输出 token 数：

```bash
for prompt_tokens in 256 512 1024 2048; do
  .venv/bin/python integrations/vllm/benchmark.py \
    --model /absolute/path/to/Qwen2.5-0.5B-Instruct \
    --prompt-tokens "$prompt_tokens" --repeats 10 \
    --output-dir "build/vllm/benchmark-${prompt_tokens}"
done
```

这四档已完成首轮测量。后续保持相同长度、block 大小和输出 token 数，记录单 token 请求 wall time、host 恢复字节、恢复耗时和缓存命中 token，不要先混入不同数据集或不同模型。

应先优化同步路径：减少 Python bytes 往返、使用 pinned host buffer、批量复制多个 layer/block，并把保存和恢复拆成可异步的 CUDA stream/event。还要分别测量 scheduler 查找、C++ `HostStore`、CPU tensor 转换、H2D/D2H 和 vLLM forward 的耗时，确认 GPU 命中变慢的具体阶段。优化后必须重新运行 `validate.py`，保留逐字节校验。

真实数据集放在可控基准之后。可以下载少量 ShareGPT 对话样本观察长度分布，但要额外构造重复请求和共享 system prompt，并报告前缀命中率；随机真实 prompt 通常不会产生足够的重复前缀，不能单独用来判断缓存实现是否有效。下载前记录来源和许可证，不把数据集放进 Git。
