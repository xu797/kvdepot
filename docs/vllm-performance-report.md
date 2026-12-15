# vLLM HostStore 恢复性能优化报告

## 目标与结论

本报告记录 kvdepot 接入 vLLM 0.35.0 后，HostStore KV 恢复路径的性能测量和优化过程。参考 LMCache 的 all-layer chunk 布局增加分组读取后，单请求 Host 恢复在 2048 token 场景快于冷算：RTX 3090、Qwen2.5-0.5B-Instruct 下，20 次中位数为 27.08 ms，对比冷算 36.14 ms；512 token 仍较慢，1024 token 接近持平。旧版每层分别查找和读取，在 2048 token 下为 44.22 ms。

最大的单项收益来自合并 H2D 拷贝：设备侧恢复时间从约 75 ms 降到约 4.4 ms。其后快速索引哈希、抽样长前缀、常数级索引哈希和直接 `memcpy` 又降低了 HostStore 的查找与 CPU 拷贝成本。当前测量中，CPU HostStore 读取仍是恢复准备阶段最大的可优化项。

## 测量配置

- GPU：NVIDIA GeForce RTX 3090。
- 推理框架：vLLM 0.35.0，uv 虚拟环境，Python 3.11。
- 模型：本地 Qwen2.5-0.5B-Instruct snapshot。
- 数据类型：FP16；eager 模式；单 GPU、单请求；每个请求生成 1 个 token。
- 主对比：512 token prompt，每档 5 次，测量 `llm.generate` wall time；启动和 cache reset 不计入 wall time。
- Host 命中恢复 496 token，即 31 个 16-token block。每个 block 196,608 bytes；每次恢复 6,094,848 bytes，5 次共 30,474,240 bytes。
- 最新 payload 布局对照额外使用 20 次重复测量；HostStore 每个 block 使用一个连续 slab，覆盖该 block 的所有 layer，并按 block 独立淘汰。
- 分项计时是同一场景 5 次请求的累计值。`key_build`、`host_copy` 和 `h2d_enqueue` 来自 CPU wall timer；`h2d_device` 来自 CUDA event。它们解释 connector 阶段，不应加到端到端 wall time 上。

基准脚本：`integrations/vllm/benchmark.py`。结果 JSON 保存在对应 `build/vllm/benchmark-*` 目录，生成的 log 和 JSON 是本机实验产物，不作为源码提交。优化演进表使用每轮 5 次测量；最新实现另做了 20 次重复测量。

## 优化演进

| 版本 | 改动 | 冷算 ms | GPU 命中 ms | GPU + Host ms | Host 命中 ms | 恢复准备累计 ms/5 次 | 关键分项累计 ms/5 次 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 初始同步路径 | Python payload snapshot、逐层恢复 | 17.28 | 28.90 | 54.21 | 55.49 | 约 131 | 未拆分 |
| C++ buffer 与 pinned staging | 直接写目标 buffer，复用 pinned 内存 | 15.29 | 未记录 | 未记录 | 51.37 | 约 108 | 未拆分 |
| CUDA stream/event | 低优先级 stream，按 layer 等待 | 15.30 | 28.53 | 50.73 | 51.58 | 未记录 | 单请求没有端到端收益 |
| 批量 HostStore 接口 | 每个 prefill 一次 Python/C++ 调用 | 15.32 | 28.56 | 49.03 | 51.14 | 107.39 | 未拆分，相对上一轮没有明确收益 |
| 单个连续 staging | 减少 NumPy view 和 buffer 请求 | 15.36 | 28.50 | 48.46 | 49.31 | 98.98 | 未拆分 |
| 合并连续 GPU block | 按 layer 检测相邻 block ID，合并 H2D 拷贝 | 15.40 | 28.09 | 35.15 | 35.22 | 28.80 | key 2.06；HostStore 21.82；enqueue 4.68；H2D 4.42 |
| 快速内存索引哈希 | 用快速混合哈希替换索引中的稳定 FNV | 15.53 | 21.34 | 25.08 | 25.81 | 16.44 | key 1.70；HostStore 10.01；enqueue 4.51；H2D 4.20 |
| 抽样长前缀 | 内存索引哈希抽样前缀 token，精确比较仍保留 | 15.00 | 20.33 | 23.73 | 23.95 | 16.05 | key 2.03；HostStore 9.24；enqueue 4.55；H2D 5.09 |
| `memcpy`，独立 payload | payload 到 staging 使用直接 `memcpy` | 15.43 | 19.80 | 22.49 | 23.06 | 13.72 | key 1.74；HostStore 7.23；enqueue 4.54；H2D 5.28 |
| 常数级索引哈希 | 仅读取结构字段、当前 block 首尾 token 和前缀首尾 token | 15.15 | 17.23 | 20.46 | **20.74** | **46.45/20 次** | key 6.53；HostStore **22.13**；enqueue 16.97；H2D 17.46 |

“Host 恢复准备累计”约等于 key 构造、HostStore 读取和 H2D 提交 CPU 时间之和。分项测量在抽样哈希和 memcpy 两轮首次加入；更早版本没有可回填的分项数据。

GPU 命中在 eager 单请求下包含 vLLM 调度与 API 开销，不能视为纯 GPU cache lookup 时间。不同轮次间存在运行时和 GPU 时钟波动，只有分项指标同步变化时才把端到端差异归因于特定改动。

## 最新实现的 20 次重复测量

对当前 `memcpy`、常数级索引哈希、每 block slab、连续 staging 和 H2D 合并版本使用相同的 512 token 场景重复 20 次：

| 场景 | 中位数 ms | P90 ms | 均值 ms |
| --- | ---: | ---: | ---: |
| 冷算 | 15.50 | 16.22 | 15.55 |
| GPU 命中 | 19.07 | 19.87 | 19.21 |
| Host 命中，独立 payload | 23.41 | 24.03 | 23.30 |
| Host 命中，每 block slab | 23.56 | 24.20 | 23.41 |
| Host 命中，常数级索引哈希 | 20.74 | 21.35 | 20.62 |
| GPU + Host | 23.25 | 23.70 | 23.16 |

Host 命中 20 次共恢复 121,896,960 bytes。独立 payload 版本恢复准备累计 57.98 ms，HostStore 查找和拷贝 32.33 ms。每 block slab 版本 HostStore 查找和拷贝 35.04 ms。常数级索引哈希版本恢复准备累计 46.45 ms，分项为 key 构造 6.53 ms、HostStore 查找和拷贝 22.13 ms、H2D 提交 16.97 ms；CUDA event 测得 H2D 设备执行 17.46 ms。Host 命中中位数比冷算高约 37%。这轮减少了长前缀哈希成本，读取分项和端到端 wall time 都出现明显下降，但仍需更多 A/B 重复确认因果关系。

## HostStore 连续 slab 对照

为减少 payload 分散分配，新增批量保存接口：每个 block 的全部 layer 共用一个连续 backing slab，索引项保存各 payload 的偏移。每个 block 是独立 eviction group，逻辑容量按 payload 字节计，淘汰时释放该 block 的全部 layer 数据。

RTX 3090、512 token、20 次测量下，独立 payload 布局 Host 命中中位数 23.41 ms、HostStore CPU 阶段累计 32.33 ms、冷算 15.50 ms。最终每 block slab 版本分别为 23.56 ms、35.04 ms 和 15.20 ms。读取没有变快，HostStore 分项略慢，差异也需考虑运行波动。保存方向有改善：population 请求 wall time 从 55.79 ms 降到 45.04 ms，connector 保存阶段从 35.24 ms 降到 25.22 ms。当前布局减少了每 layer 的独立分配并缩短保存阶段，没有解决恢复读取成本。

GPU 逐字节恢复、connector 场景和小容量 eviction 测试通过。一次整批 prompt 共用 slab 的设计改变了 eviction 命中行为，已改为每 block 一个 slab；修复后原有 16 个场景全部通过。下一步应定位 HostStore 哈希查找和 LRU 更新成本，而不是继续扩大 slab。

## 早期长上下文测量

在当前批量和合并优化之前，同一 RTX 3090、vLLM 0.35.0 配置下完成过 256～2048 token 的 5 次测量。该结果建立了 Host 恢复随字节量增长的初始趋势，不能代表当前实现：

| prompt token | 冷算 ms | GPU 命中 ms | Host 命中 ms | GPU + Host ms |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 15.88 | 20.63 | 32.24 | 32.38 |
| 512 | 17.28 | 28.90 | 55.49 | 54.21 |
| 1024 | 21.50 | 43.13 | 96.30 | 94.97 |
| 2048 | 38.35 | 79.96 | 194.96 | 192.05 |

## 结果分析

### H2D 调用粒度

最初每个 layer/block 分别提交拷贝，512 token 场景约有 744 次小拷贝。CUDA event 测得 H2D 设备时间约 74–75 ms。按 layer 合并相邻 GPU block 后，H2D 调用通常降到每个连续 block run 每层一次；本机分配连续时约 24 次。设备时间降到约 4.0–4.4 ms，Host 命中中位数从约 49.7 ms 降到 35.2 ms。这是目前最大的一次性能提升。

### HostStore 哈希与读取

稳定 FNV 哈希按字节遍历模型字符串和完整前缀，适合提供可复现 fingerprint，但作为每次内存索引查询的哈希成本较高。索引改用快速混合哈希后，HostStore 查找和拷贝累计时间从 21.82 ms 降到约 10.01 ms/5 次。之后只对长前缀抽样固定位置参与索引哈希，完整 key equality 仍检查每个 token，CPU 时间降到约 9.24 ms/5 次。

把 payload 到 pinned staging 的复制明确改为 `memcpy` 后，最近一轮 HostStore 时间为 7.23 ms/5 次，Host 命中中位数为 23.06 ms。`std::copy` 对 `std::byte` 连续区间通常也会被编译器优化成类似操作，因此这轮下降可能同时受到系统运行状态和 GPU 时钟波动影响；需要更多重复次数确认 `memcpy` 是否带来稳定收益。

### 端到端差距

最近一轮 Host 命中仍比冷算慢约 7.63 ms。connector 的恢复准备累计为 13.72 ms/5 次，即约 2.74 ms/请求；其中 HostStore CPU 读取约 1.45 ms/请求。其余差距还包括 vLLM 调度、恢复请求处理以及 Host 路径本身的调用开销。单请求 eager 测量没有足够并发来隐藏这些成本。

最近轮次的 `gpu_hit` wall time 也会受 vLLM 请求管理、缓存调度和运行时波动影响，因此报告重点比较同轮次的 Host 命中与冷算，不将不同运行轮次间的微小差异解释为确定性收益。

## 正确性与工程检查

每次涉及恢复布局、HostStore 索引或 payload 拷贝的改动后，执行 vLLM GPU correctness validation。最近的验证覆盖 baseline、connector 和小容量 eviction；Host 命中字节数、GPU 命中 token 数、逐字节恢复验证和生成 token 均符合预期。

最近本地回归结果：Python 测试 12 项通过，CTest 3 项通过，C++ binding 构建通过，Python 文件编译检查通过，`git diff --check` 通过。RTX 3090 上 connector 和 eviction 共 16 个场景全部通过。

## 下一步

当前 HostStore 已为每个 block 的 layer payload 使用连续 slab，但索引仍保存完整 `BlockKey`。connector 已允许一个 scheduler step 携带多个完整 prefill，并为每个 prefill 保留独立 staging 直到 layer event 完成。批量请求下的 HostStore 读取与 forward 重叠还没有 GPU 实测，下一轮应先完成这组验证，再把常数级索引哈希与完整 equality、LRU 更新的成本拆开测量。

之后需要对每种存储布局进行至少 20 次重复测量，报告 median、P90 和置信范围，并在 256、512、1024、2048 token prompt 上复测。并发与真实数据集实验应放在单请求恢复达到与冷算接近后进行；当前 connector 仍只支持单请求、单 GPU 和限定的 FP16 Qwen2 路径。

## 批量请求首轮测量

为确认批量是否能摊薄固定开销，新增 `integrations/vllm/batch_benchmark.py`。它先用同一批请求填充 HostStore，再分别测冷算、vLLM 原生 GPU prefix 命中、connector GPU 命中和 Host 命中；每次 Host 命中都校验恢复字节数，容量按所有唯一完整 block 计算，避免淘汰造成假命中。当前版本仍使用同步 scheduler、关闭 chunked prefill 和异步调度，因此报告中的 `overlap_verified` 为 false。

RTX 3090、vLLM 0.35.0、Qwen2.5-0.5B-Instruct、512 token、每批 5 次、每个 batch 成员使用不同前缀的结果如下。表中是 `llm.generate` 批量 wall time 的中位数；启动、填充和 reset 不计入测量。

| batch size | 冷算 | 原生 GPU 命中 | connector GPU 命中 | connector Host 命中 | Host 恢复字节/5次 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14.92 ms | 15.38 ms | 19.00 ms | 21.38 ms | 30,474,240 |
| 2 | 29.26 ms | 30.62 ms | 38.18 ms | 45.27 ms | 60,948,480 |
| 4 | 41.11 ms | 29.95 ms | 46.36 ms | 56.71 ms | 121,896,960 |

batch 4 的冷算吞吐为约 96.4 request/s，Host 命中约 68.1 request/s；batch 2 分别约 68.5 和 43.6 request/s。诊断显示 batch 4 的 connector prefill 实际按 `1+3` 分成两个 scheduler step，batch 2 也需要结合 `prefill_batch_sizes` 查看实际分组，不能把命令行 batch size 当成单步并发数。Host 路径的固定恢复成本随请求数增加，当前没有被 forward 隐藏。原生 GPU prefix 命中在 batch 4 明显受益于 GPU 批处理，但 connector GPU 命中仍有额外调度开销。

这组结果支持当前判断：小模型的单次 prefill 成本太低，Host 恢复不能仅靠扩大 batch size 获得收益；目前代码的 CUDA stream/event 只保证恢复拷贝不阻塞提交线程，并不证明它已经和另一批请求的 forward 重叠。下一步应先适配真正的异步 scheduler 或 chunked prefill，再用较大模型和更长共享前缀测 TTFT、吞吐及 P50/P95。

## 对照 LMCache 官方实现

2026-12-15 检查 LMCache 官方仓库当前 HEAD `b086ca30f65f53e3c0bbfa917aeb44b0b110b915`。vLLM 集成位于 `lmcache/integration/vllm/lmcache_mp_connector.py` 和 `lmcache/integration/vllm/vllm_multi_process_adapter.py`。scheduler 查找支持异步等待；worker 将 retrieve 提交给独立 LMCache 服务，使用 future 和 CUDA event 跟踪传输。LMCache 的 vLLM `wait_for_layer_load` 当前返回，不在 CPU 上同步等待，实际就绪顺序由传输 event 管理。LMCache 还支持 eager prefetch，在请求进入等待队列时就开始查找和预取。

官方文档的单请求实测表明 CPU L1 命中可以比重计算快：`docs/source/mp/p2p_deployment.rst` 明确说明请求逐个发送，单 GPU H200、Qwen3-8B；约 3500 token 时，未缓存 TTFT 为 103 ms，本机 LMCache L1 为 50 ms，peer RDMA 为 62 ms；约 14000 token 时分别为 445、94、118 ms。这里的 L1 是服务器 CPU 内存缓存，peer 是远端 RDMA。另一个 `docs/source/getting_started/benchmarking.rst` 示例使用 4 个 inflight 请求，测的是持续工作负载，不能与逐个发送的 P2P 数据混为一谈。

所以“没有并发就绝不可能加速”并不成立。即使单请求没有其他请求的 forward 可用于隐藏 H2D，只要省下的 prefill 计算时间大于前缀查找、Host 读取、H2D 和调度总成本，恢复仍会更快。LMCache 官方单请求结果支持这一点；其 H200、8B 模型和数千至上万 token 的结果不能直接外推到 3090、0.5B 模型。

对照也暴露了当前实现和基准的缺口：我们的 connector 在 `get_num_new_matched_tokens` 立即从已同步的 worker inventory 算命中，并返回 `async=False`；`start_load_kv` 随后在 worker hook 中执行 C++ HostStore 读取、构造 key 和排队 H2D。H2D 由低优先级 stream 提交，并按 layer event 等待，但 HostStore 读取本身仍在调用线程上，scheduler 没有提前启动检索，也没有实现 LMCache 的异步请求状态和预取 future。当前端到端数据因此更接近“同步查找和恢复”的结果。

首轮批量数据也需要谨慎解读：`batch=4` 时实测 scheduler 分成 `1+3` 两步，且 `enforce_eager=True`、无 chunked prefill；它没有验证“其他请求的 forward 与 Host 传输重叠”。更重要的是，这组只有 5 次重复，适合发现行为和调度分组，不足以作为稳定性能结论。原始 JSON 位于 `build/vllm/batch-benchmark-b1/`、`batch-benchmark-b2/` 和 `batch-benchmark-b4/`。

接下来应把两个问题分开验证。第一，在当前 3090 上使用同一模型、prompt、cache 容量和请求路径，把长度扫到 512、1024、2048，并至少做 20 次重复，确认本机 Host 恢复的盈亏平衡长度；如要证明大模型收益，再由本机准备更大模型权重后运行同一基准。第二，参考 LMCache 的设计，在 vLLM scheduler 等待期间异步查询和预取，使用 future/event 管理 HostStore 读取及 H2D，并确保请求在数据真正就绪前不会进入使用 KV 的 forward。单请求直接收益和并发重叠收益需分别报告，不能互相代替。

官方参考源码与文档（固定到本次检查的 commit）：

- [vLLM LMCache connector 的异步 retrieve 提交与 layer hook](https://github.com/LMCache/LMCache/blob/b086ca30f65f53e3c0bbfa917aeb44b0b110b915/lmcache/integration/vllm/lmcache_mp_connector.py#L1214-L1274)
- [connector scheduler 接口中的异步命中约定](https://github.com/LMCache/LMCache/blob/b086ca30f65f53e3c0bbfa917aeb44b0b110b915/lmcache/integration/vllm/lmcache_mp_connector.py#L1525-L1555)
- [LMCache 按 KV group 注册 chunk 布局](https://github.com/LMCache/LMCache/blob/b086ca30f65f53e3c0bbfa917aeb44b0b110b915/lmcache/v1/client/worker_transfer.py#L959-L1040)
- [LMCache 的 chunk payload 按层组织为一个 group tensor](https://github.com/LMCache/LMCache/blob/b086ca30f65f53e3c0bbfa917aeb44b0b110b915/lmcache/v1/client/worker_transfer.py#L1049-L1078)
- [LMCache Host 对象组选择 direct copy 或 transfer kernel](https://github.com/LMCache/LMCache/blob/b086ca30f65f53e3c0bbfa917aeb44b0b110b915/lmcache/v1/multiprocess/object_group_transfer/gpu_dma.py#L62-L105)
- [单请求、单 H200 的 LMCache 本机 L1 与 RDMA TTFT 数据](https://github.com/LMCache/LMCache/blob/b086ca30f65f53e3c0bbfa917aeb44b0b110b915/docs/source/mp/p2p_deployment.rst#L236-L304)
- [LMCache 持续 benchmark 的 4 inflight 示例](https://github.com/LMCache/LMCache/blob/b086ca30f65f53e3c0bbfa917aeb44b0b110b915/docs/source/getting_started/benchmarking.rst#L80-L95)

## 优化前的 3090 单请求盈亏平衡复测

2026-12-15 在 RTX 3090、驱动 580.196.07、vLLM 0.35.0、PyTorch 2.14.0+cu130、Qwen2.5-0.5B-Instruct 上，对 512、1024 和 2048 token prompt 各运行 20 次。每个引擎启动、预热和缓存 reset 均在计时外；比较一次最多生成 1 token 的 `llm.generate` wall time。原始 JSON 和完整日志保存在 `build/vllm/threshold-{512,1024,2048}/`。

| prompt token | 可复用 token | 冷算 P50 / P90 ms | GPU 命中 P50 / P90 ms | Host 命中 P50 / P90 ms | 每次 Host KV 恢复 | HostStore CPU 读取 ms/请求 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 496 | 15.02 / 15.43 | 18.32 / 19.08 | 20.76 / 21.68 | 5.81 MiB | 1.18 |
| 1024 | 1008 | 20.80 / 21.76 | 21.98 / 23.26 | 26.66 / 28.30 | 11.81 MiB | 3.41 |
| 2048 | 2032 | 36.02 / 38.31 | 32.06 / 32.46 | 44.22 / 44.98 | 23.25 MiB | 9.43 |

这组数据是在 all-layer block 分组读取之前测得：当时 Host 命中在 512～2048 token 都慢于冷算，2048 token 约慢 8.20 ms。它是优化前基线，不代表当前实现。该基准一次只恢复 23.25 MiB，官方 Qwen3-8B 的 3500 token 场景约为 0.46 GiB，Host 字节量约大 20 倍，同时模型计算量和 GPU 平台也完全不同。

2048 token、20 次 Host 命中累计恢复 499,384,320 bytes；分项累计 HostStore CPU 查找与复制 188.58 ms，约 9.43 ms/请求，key 构造约 2.50 ms/请求。这是分组读取优化前的分项基线。

## 参考 LMCache 布局的 all-layer block 读取

LMCache 的 vLLM worker 按 KV group 和 chunk 组织 Host 对象，布局描述显式包含该组层数和 chunk slots。对照这一点，我们发现 kvdepot 虽然已把一个 block 的所有 layer payload 放进同一连续 slab，恢复时仍为每一层单独构造长前缀 key、做哈希索引查找，再从多个 slab 偏移复制。

本轮保持现有逐层 `BlockKey`，将 HostStore 查询改为每个 block 只查一次首层 key。C++ 分组读取从同一 slab 取得所有层，并直接按 layer-major 写入 pinned staging；每个共享组保存稳定的成员迭代器，读取时一起刷新 LRU，避免某个较旧的 layer entry 让整个 block 被提前淘汰。scheduler inventory 也用一条 group key 检查完整 block。这样既减少了 key 构造和索引查找，也保留全层原子淘汰与现有 layer-major H2D 合并路径。

GPU correctness validation 的 16 个缓存和 eviction 场景通过。另对 2048 token prompt 的 Host 与 GPU+Host 路径各执行两次逐字节恢复检查，恢复字节数分别与校验字节数完全相等。

最终 LRU 语义修正版本的 20 次测量，结果保存在 `build/vllm/grouped-restore-final-{512,1024,2048}/`：

| prompt token | 冷算 P50 / P90 ms | GPU 命中 P50 / P90 ms | Host 命中 P50 / P90 ms | 每次恢复 KV | HostStore CPU 读取 ms/请求 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 15.03 / 15.58 | 16.03 / 16.75 | 18.50 / 19.23 | 5.81 MiB | 0.60 |
| 1024 | 21.30 / 23.17 | 18.02 / 18.84 | 20.85 / 21.82 | 11.81 MiB | 1.49 |
| 2048 | 36.14 / 37.27 | 21.53 / 22.38 | **27.08 / 27.65** | 23.25 MiB | **2.77** |

2048 token 的 Host 命中中位数比冷算低 9.06 ms，约快 25%；同一场景 GPU+Host 命中为 26.65 ms。优化前 Host 命中为 44.22 ms，分组读取后降至 27.08 ms；CPU HostStore 分项从 9.43 ms 降到 2.77 ms，key 构造从 2.50 ms 降到 0.11 ms，恢复准备总时间从 14.03 ms 降到 4.78 ms。2048 token 独立复测为冷算 35.58 ms、Host 命中 27.20 ms。512 token 仍慢约 3.47 ms；1024 token 的中位数差约 0.46 ms，属于接近持平，需要更稳定的置信区间测量后再判断是否已过盈亏平衡点。

该收益在同步、单请求、无并发的测量下出现，因此不依赖请求间的 forward/H2D 重叠。最终版本对 2048 token Host 路径逐字节验证两次，恢复 49,938,432 bytes，验证字节数相等；GPU+Host 混合路径恢复并验证 49,545,216 bytes。下一步可以继续优化 HostStore 与 staging 的拷贝吞吐，并在更长上下文下测盈亏边界；异步预取仍是减少查询等待和支持并发隐藏传输的独立工作。
