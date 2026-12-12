# CUDA 传输后端

阶段 4 在纯 CPU 缓存之外加入可选的 `kvdepot::cuda` 库。它负责将调用方设备缓冲区的 KV 字节保存到 `HostStore`，或者从 `HostStore` 恢复到设备缓冲区；不运行模型、不转换布局，也不管理推理引擎的显存分配。

## 构建与运行

需要能够访问 GPU 的 NVIDIA 驱动、CUDA Toolkit、CMake 和 C++20 编译器。当前实现只调用 CUDA Runtime API，不含 kernel，所以使用普通 C++ 编译，不启用 CUDA 语言或调用 nvcc 编译 `.cu` 文件。

```bash
cmake --preset cuda
cmake --build --preset cuda --parallel
ctest --preset cuda --verbose
./build/cuda/kvdepot_cuda_demo
```

多版本 CUDA 共存时显式指定 Toolkit，例如本机验证使用：

```bash
cmake --preset cuda -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
```

测试和示例需要真实 GPU；驱动不可用、设备不可见或 CUDA 操作失败会返回非零退出码，不静默跳过。本机环境为 RTX 3090（24 GiB）、驱动 580.178.04、CUDA Runtime 12.8；`nvidia-smi` 中的 CUDA 13.0 表示驱动支持的 CUDA 版本，不表示程序链接了 Toolkit 13.0。

CPU 构建命令仍为 `cmake --preset dev`。`KVDEPOT_ENABLE_CUDA` 默认为 `OFF`，此时不查找 Toolkit、不编译 CUDA 实现，也不向核心库添加 CUDA 头文件或链接依赖。`kvdepot/cuda_transfer.hpp` 是需要 CUDA 的专用入口，CPU 程序不要包含它。

## 容量与资源所有权

`CudaTransfer(staging_capacity_bytes)` 在当前 CUDA device 上创建一个 nonblocking stream、一个禁用计时的 event，以及一个固定大小的 pinned host 缓冲区。三者按 RAII 释放，构造失败时释放已经创建的资源。

首版采用**单槽位池**：一个对象同时只能处理一笔传输。槽位在构造时分配，此后重复使用，不按请求扩大，也不会为 `busy` 请求继续分配 pinned memory。这让资源上限和状态转换容易理解；后续有测量依据后再扩展并发槽位。

| 内存 | 所有者 | 限制 |
| --- | --- | --- |
| GPU source / destination | 调用方 | 调用方分配、预算和释放；后端不分配设备内存 |
| pinned staging | `CudaTransfer` | 每个对象固定 `staging_capacity_bytes`；多对象总量由调用方控制 |
| CPU 持久缓存 | `HostStore` | 独立的 `capacity_bytes`，只计算 payload |
| 普通 CPU 临时副本 | 当前操作 | 保存提交/恢复读取时产生，不包含在 pinned 限额中 |

单笔 block 必须放进 staging，恢复时也必须放进目标显存；当前不做分块搬运。HostStore 容量在保存提交时检查，不与 staging 容量绑定。构造 staging 容量为 0 会抛出 `std::invalid_argument`。

## 保存到 host store

```text
idle --begin_save--> saving --finish_save--> idle
```

1. `begin_save(key, source, bytes, producer_ready)` 校验 key、指针和容量，排入 device→pinned 的异步复制，并记录完成 event。
2. 此时数据尚未发布到 HostStore。调用方可以做其他 CPU 工作，或用 `ready()` 查询设备复制是否完成。
3. `finish_save(store)` 等待 event，将 pinned 字节复制到普通 `ByteBuffer`，然后调用 `store.put`。
4. 返回 `PutStatus` 后释放槽位，包括 host 容量拒绝的情况。若普通 CPU 分配或 `store.put` 抛出分配异常，槽位仍为 `saving`，可以重试 `finish_save` 或调用 `cancel`。

HostStore 不需要在 `begin_save` 时存在，后端不会持有它的指针。显存 source 在复制完成前必须保持有效且不可被修改；最简单的规则是等 `finish_save` 返回再使用或释放 source。

## 从 host store 恢复

```text
idle --begin_restore--> restoring --finish_restore--> idle
```

1. `begin_restore(store, key, destination, destination_capacity, destination_ready)` 先验证输入，再通过 `store.get` 取得拥有所有权的副本。
2. 检查 payload 能否放入 staging 和 destination，然后复制到 pinned 槽位，排入 pinned→device 的异步复制并记录 event。
3. `finish_restore()` 等待设备复制完成并释放槽位。

`begin_restore` 返回 `started` 后，HostStore 中的原值可以被修改、淘汰或清空，传输仍使用自己的 staging 快照。目标显存直到完成前都必须有效，不能由其他 stream 同时写入或在没有依赖的情况下读取。

`store.get` 命中会刷新 LRU 并计入 host 的读字节/查询统计，即使后续发现 staging 或 destination 太小而拒绝。后端暂不提供 GPU 带宽指标，host 统计只反映 CPU 缓存操作。

## 跨 stream 的显式依赖

内部 stream 使用 `cudaStreamNonBlocking`，不会自动等待默认 stream。普通 host→device `cudaMemcpy` 对 pageable host 数据也可能在 GPU 写入真正完成前返回，不能据此推断另一个 stream 已经可以读取 source。

最简单的用法是在初始化 source 后同步初始化所在的 stream，再调用 `begin_save`。示例使用 `cudaStreamSynchronize(nullptr)` 等待默认 stream。

异步用法是调用方在 producer stream **先记录** event，再把它传入 `begin_save`。后端先排入 `cudaStreamWaitEvent` 再排入复制。恢复时的 `destination_ready` 同理，用于等待之前使用目标缓冲区的 GPU 工作结束。传入未记录的 event 不会形成预期依赖；调用方必须保证 event 有效，并已覆盖需要等待的工作。

若下一步 GPU 操作需要直接消费恢复结果，可在 consumer stream 排入：

```cpp
cudaStreamWaitEvent(consumer_stream, transfer.completion_event(), 0);
```

该 event 由后端持有，不能由调用方销毁或重新记录。应在 `finish/cancel` 和下一笔传输之前排入 consumer wait，因为下一笔传输会重用同一个 event。消费方的显存生命周期及后续写入依然由调用方负责；`finish_restore` 只等待复制，不等待 consumer 的后续工作。

## 状态、拒绝和异常

| 状态 | 含义 | 可执行操作 |
| --- | --- | --- |
| `idle` | staging 空闲 | `begin_save` / `begin_restore`；`ready` 为 true；`cancel` 无操作 |
| `saving` | 保存操作已提交，可能已经设备完成但尚未 host 提交 | `ready`、`completion_event`、`finish_save`、`cancel` |
| `restoring` | 恢复操作已提交，槽位尚未释放 | `ready`、`completion_event`、`finish_restore`、`cancel` |
| `failed` | CUDA 提交或完成检查失败 | 读取状态/配置、销毁对象；不再重用槽位 |

非 idle 的正常传输收到新的 `begin_*` 返回 `busy`，即使 `ready()` 已为 true 也一样。必须先 finish 或 cancel。错误的 finish 类型、idle 时请求 completion event、失败后继续传输会抛出 `std::logic_error`。

`TransferStatus` 包含 `started`、`busy`、`invalid_key`、`invalid_buffer`、`too_large`、`cache_miss`。拒绝不会排入新的设备复制；验证拒绝后对象保持 idle。source 字节数和 destination 容量必须非零，指针必须指向本对象 device 的普通 device memory；当前不接受 pageable/pinned host 指针或 managed memory。

指针属性检查无法证明调用方传入的容量真实有效。调用方必须保证实际分配大小覆盖传输范围，不得提供悬空指针，也不得在操作期间 reset CUDA context。

CUDA Runtime 错误通过带原始 `cudaError_t` 的 `CudaError` 抛出。复制提交、event 记录或完成检查失败时将对象置为 `failed`；部分提交失败会尝试排空已有工作，禁止提前重用 pinned 槽位。设备故障可能影响整个 context，不能依靠重建一个对象保证恢复。

`cancel()` 是等待并丢弃未提交的保存结果，不是真正中断 GPU DMA；对恢复调用 cancel 也不会回滚已经写入的显存。析构同样等待内部 stream，再释放资源，但不会自动将保存结果写入 host。析构不能报告 CUDA 错误，正常流程应显式 finish/cancel 来检查结果。

接口单线程使用，不支持并发调用同一个 transfer/store。对象捕获构造时 device，操作临时切换到该 device 后恢复调用方选择；本阶段实测范围为单张 3090，多 GPU 场景不在验收范围内。

## 验证与阅读顺序

`tests/cuda_transfer_test.cpp` 使用合成数据，不下载模型，覆盖：

- 不同大小 payload 反复保存/恢复，逐字节和 checksum 校验，固定槽位复用。
- 保存未提交时不可见，完成但未 finish 时仍 busy，恢复快照不受 host clear 影响。
- staging、destination、host 三种独立容量限制，以及拒绝后原值不变。
- 无效 key、空/host 指针、错误 finish 顺序、cancel 和未完成对象析构。
- producer event、目标缓冲区就绪 event 和 consumer event 依赖。

可以进一步运行 CUDA 内存检查：

```bash
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build/cuda/kvdepot_cuda_tests
```

多 Toolkit 环境建议使用与构建对应的工具路径，例如 `/usr/local/cuda-12.8/bin/compute-sanitizer`。普通 GitHub hosted CI 继续运行 CPU 路径和所有代码格式检查；真实 CUDA 测试需要本机或带 GPU 的 runner，不把无 GPU 的编译成功等同于传输验收。

本阶段本机验证结果：`ctest --preset cuda` 四项通过；CUDA 示例完整比对 16384 字节成功；Compute Sanitizer 输出 `ERROR SUMMARY: 0 errors` 与 `LEAK SUMMARY: 0 bytes leaked in 0 allocations`。此外，单独关闭 CUDA 并禁用 CUDAToolkit 查找的构建通过全部 CPU 测试，CPU 测试程序也没有 CUDA 动态链接依赖。尚未进行 CUDA 带宽基准或真实模型推理测量。

建议先看 `examples/cuda_roundtrip.cpp`，再读 `include/kvdepot/cuda_transfer.hpp`、`cuda/cuda_transfer.cpp`，最后对照测试查看跨 stream 的 event 顺序。
