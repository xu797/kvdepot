# 端到端缓存演示与性能测量

阶段 5 将已有的前缀规划、HostStore 和 CUDA 传输接成完整流程：模拟产生 KV → 保存到 host → 释放旧 GPU KV → 对新请求查找共享前缀 → 重新分配显存 → 恢复前缀 → 验证数据。

所有数据都在本地生成，不下载模型。这里的 prefill 是 CPU 生成确定性字节并上传到 GPU，不包含 attention 或模型前向计算。

## 一次运行完整流程

建议用新的 `cuda-release` 预设测量，避免把 Debug 开销混入结果：

```bash
cmake --preset cuda-release -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake --build --preset cuda-release --parallel
ctest --preset cuda-release
./build/cuda-release/kvdepot_cache_demo
```

`CUDAToolkit_ROOT` 按本机安装位置调整；只有一个默认 Toolkit 时可省略。运行需要真实 GPU。程序失败时返回非零退出码，不会把未执行的 GPU 检查视为成功。

默认配置如下：

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `--blocks` | 8 | 原请求的完整 block 数 |
| `--reuse-blocks` | 4 | 新请求与原请求共享的完整 block 数 |
| `--block-tokens` | 16 | 每个 block 的 token 数 |
| `--suffix-tokens` | 3 | 新请求末尾额外的不完整 token 数 |
| `--layers` | 4 | 模拟模型层数 |
| `--kv-heads` | 4 | KV head 数 |
| `--head-dim` | 64 | head dimension |
| `--rounds` | 3 | 计时轮数，另有一轮不报告耗时的完整预热 |

数据类型固定为 FP16，每个层 block 的布局按 `[K/V=2][tokens][KV heads][head dimension]` 计算字节数。默认每层 block 为 `2 × 16 × 4 × 64 × 2 = 16384` 字节，原请求共 32 个层 block、512 KiB payload。实际内容是由完整 key 生成的原始字节，不是有数值意义的 FP16 KV。

`reuse-blocks` 必须在 0 到 `blocks` 之间；`suffix-tokens` 必须小于 `block-tokens`，允许为 0。其余数值必须为正，并检查整数解析、形状范围和大小计算溢出。配置过大仍可能导致分配失败，程序会报告错误。`--help` 查看用法。

## 每轮的行为

原请求 token 为连续整数。新请求复制原请求；如果不是全部复用，就在 `reuse-blocks × block-tokens` 位置替换一个 token，然后追加不完整尾部。因此当前 block 后面的完整前文都改变，不能继续复用后续 block。

例如默认请求长度为 131：前 64 个 token 命中，剩余 67 个 token 未命中，包括改变上下文之后的 64 个 token 和额外的 3 个尾部 token。

每一轮都创建空 HostStore 和固定单槽位的 CudaTransfer，按以下顺序执行：

1. 在空 host store 上查询新请求，确认完全未命中。
2. 为原请求的每个层 block 生成确定性数据，并上传到旧 GPU 缓冲区。
3. 逐个层 block 保存到 host，检查总条目数、写入字节数和零 host 淘汰。
4. 显式 `cudaFree` 旧 GPU KV，然后清空旧指针。只有这一步成功后才继续。
5. 对新请求规划前缀，检查命中长度、后缀长度和恢复 key 顺序。
6. 分配新的目标显存并填充 `0xa5`，作为未写入区域的标记。CUDA 可能复用相同地址，这不影响“旧分配已释放、新分配已初始化”的语义。
7. 仅恢复计划中的层 block，核对 host 读取次数和字节数。
8. 从目标显存读回全部字节，与重新生成的预期结果逐字节比较，同时校验 checksum。没有复用的后缀区域必须仍为 `0xa5`。

该演示由调用方显式释放 GPU 缓冲区来模拟 GPU 淘汰，没有实现 GPU LRU 管理器。HostStore 的 payload 容量恰好容纳整个原请求，所以不发生 host 淘汰。未命中后缀只被标记为需要计算，本演示不执行后缀模型计算。

完整 block 按 block-major、layer-major 顺序平铺到设备缓冲区；末尾额外空间为不完整 token 预留。由于演示不计算后缀，所有未恢复空间只检查是否保持标记值。

## 耗时的精确定义

所有计时使用 `steady_clock` 的 CPU wall time，单位为 ms。每笔 CUDA 传输都在 finish 中等待完成，因此记录的不是仅提交异步调用的耗时。输出是逐轮数据，不自动汇总为分位数。

| 输出 phase | 包含内容 |
| --- | --- |
| `cold_miss_plan` | 空缓存上的前缀规划，包括构造 key 和第一个未命中查询 |
| `simulated_prefill` | 确定性 CPU 字节生成、临时 payload 分配、上传及等待；不是模型 prefill 时间 |
| `save_d2h_and_host_put` | 所有层 block 的 begin/finish：D2H、event 等待、pinned→普通内存复制、key 和 payload 分配、HostStore 插入 |
| `release_gpu_kv` | 显式释放旧 GPU 分配 |
| `host_prefix_plan` | 已填充 host store 上的前缀规划，包括全部需要检查的 key 构造、哈希和查找 |
| `allocate_and_initialize_destination` | 新 GPU 分配、填标记值和等待 |
| `restore_host_get_and_h2d` | HostStore get 副本、复制到 pinned staging、H2D 和等待；只处理缓存前缀 |

上下文初始化、初始 GPU 缓冲区与 staging 分配、工作负载及原始 key 生成、日志输出、最终回读与数据校验不在这些分段计时内。预热运行完整流程，包括校验，但不将它的耗时输出为测量轮次。CUDA 上下文预热不等于 host cache 已命中：每个计时轮仍会新建空 HostStore。

传输阶段的 `effective_MiB_per_s` 是该阶段 payload 总量除以整个 API 流程耗时，**不是纯 DMA 或 PCIe 峰值带宽**。一次只传一个层 block，保存总量和恢复总量通常不同；不能直接比较两段总耗时就声称某个方向更快。

`cold_miss_plan` 遇到第一个未命中即可停止，`host_prefix_plan` 则需要检查所有命中层，并可能检查下一个未命中 block，所以后者比前者慢是正常现象。两者都不包含实际模型计算，不能据此计算推理加速比或首 token 延迟收益。

## 复现不同场景

```bash
# Default shared prefix: 64 cached tokens, 67 uncached tokens.
./build/cuda-release/kvdepot_cache_demo

# Entire request cached, with no incomplete tail.
./build/cuda-release/kvdepot_cache_demo --reuse-blocks 8 --suffix-tokens 0

# Context changes from the first token; nothing is restored.
./build/cuda-release/kvdepot_cache_demo --reuse-blocks 0

# Larger blocks: 64 KiB per layer block, 2 MiB saved, 1 MiB restored.
./build/cuda-release/kvdepot_cache_demo --block-tokens 64
```

输出记录项目版本、编译器和构建类型、CPU/GPU、CUDA Runtime/Driver、所有工作负载参数、GPU/host/pinned 字节数、计时口径、逐轮数据和验证结果。要保留更多轮次：

```bash
./build/cuda-release/kvdepot_cache_demo --rounds 10 > build/cuda-release/lifecycle.txt
```

对比前后实现时同时记录 Git 版本与工作区修改、编译参数和机器负载，不要把 sanitizer 或 Debug 结果与 Release 比较。本机两组初始实测和原始输出见[生命周期测量结果](lifecycle-results.md)。

## 验证和限制

`cuda` 与 `cuda-release` 默认共 8 项测试：三套 CPU 测试、CUDA 后端测试，以及生命周期共享前缀、完整命中、完全未命中和非法参数检查。完整命中用例没有尾部，共享/未命中用例带不完整尾部；所有正常场景都检查字节内容和多轮一致性，不设速度阈值。

```bash
ctest --preset cuda-release -L lifecycle --verbose
/usr/local/cuda-12.8/bin/compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build/cuda-release/kvdepot_cache_demo --rounds 1
```

CPU-only 构建不编译此程序，也不需要 GPU。当前只支持单 GPU、串行 staging 传输、FP16 大小的合成字节，不包含模型权重、压缩、层间流水或跨进程缓存。保存前文的 key 仍有随上下文增长的内存/哈希开销，尚未做长上下文优化。

代码阅读入口为 `examples/cache_lifecycle.cpp`：`Workload` 构造请求与容量，`run_round` 对应完整生命周期，`run` 负责预热、重复测量和输出。
