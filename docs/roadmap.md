# kvdepot 开发路线图

## 项目目标

实现一个小而清楚的 C++ KV cache 库，展示 LMCache 一类系统的核心思路：将 attention KV 数据表示为可复用的数据块，根据 token 前缀和模型上下文查找已有数据，并在 GPU 与更大容量的 host 内存之间搬运数据。

这是一个用于学习的独立实现，不追求一开始就覆盖 LMCache 的全部功能。优先保证小范围内的正确性、可读性和可测试性。

## 目标环境与约束

- C++20、CMake、Linux，单张 NVIDIA RTX 3090（通常有 24 GiB 显存）。
- 核心库应能在没有 CUDA 和推理框架的情况下构建、测试和使用。
- GPU 显存是有容量上限的缓存层，不能假设所有 KV 数据都能放进 3090。
- CUDA 传输可使用 pinned host memory，但必须有可配置的内存上限。
- 显式表达张量布局和元数据；不要把某个模型的 head 数、数据类型或层数写死在缓存实现中。
- 在本地数据块生命周期和传输路径正确之前，暂不实现分布式缓存、磁盘持久化、量化和推测解码。

## 阶段与验收标准

### 阶段 0：项目骨架与工程约定（已完成）

建立库、示例和测试的目录结构，使用 CMake 管理构建，提供格式配置、构建说明和 CI。核心 CPU 路径不依赖 CUDA；测试先使用 CTest 和项目内的小型测试程序，避免为了空骨架引入外部依赖。

**完成标准：**全新 checkout 按文档命令可以配置、构建、运行测试和示例；CI 执行同一套 CPU 检查。

**实现说明：**当前使用 CMake 预设、CTest、无第三方依赖的测试程序和 GitHub Actions CPU/格式检查。格式检查在 CI 中安装 `clang-format`。

### 阶段 1：KV 数据块模型与 CPU 缓存（已完成）

定义缓存配置、张量/数据块形状、数据类型、模型身份、token 身份和拥有数据的字节缓冲区。实现有容量限制的 host store，支持插入、查找、读取、删除和清空。先采用简单的 LRU 淘汰策略，并将 API 限定为单线程。

缓存 key 必须携带足够上下文，避免在模型或 KV 布局不兼容时错误复用。只有 token 序列及相关模型和缓存元数据都匹配，数据块才能复用。

**完成标准：**单元测试覆盖命中、未命中、覆盖写入、容量、淘汰和元数据不兼容；小示例能存入并读回已知字节，不依赖 CUDA。

**实现说明：**`CacheConfig` 描述模型、KV 形状、数据类型、block token 数和容量。`BlockKey` 包含模型 ID、数据类型、KV head 数、head dimension、block token 数、layer index、token 起点和当前 block 的 token 序列；阶段 2 增加了起点之前的完整 token 前缀。`HostStore` 按 payload 实际字节数限制容量，读取返回副本并刷新 LRU 次序。容量按 `HostStore` 构造参数单独传入，配置结构暂不与 store 生命周期耦合。该版本按单线程使用；block payload 的内部张量布局仍由调用方约定。

### 阶段 2：前缀匹配与请求规划（已完成）

实现确定的数据块边界和前缀查找。给定 token 序列，返回最长的完整缓存前缀以及未缓存后缀长度。将 token 到数据块的映射与底层存储分开。加入稳定哈希并在命中时校验完整 key；哈希只用于索引，不能代替 token 相等性判断。

**完成标准：**测试覆盖共享前缀、最后一个不完整数据块、空输入、哈希碰撞（可注入测试哈希）以及不同数据块位置上的未命中。

**实现说明：**`make_block_keys` 按固定边界为每个完整 block 的每一层生成 key；`plan_prefix` 从起点逐块检查，遇到任何一层缺失就停止，返回命中 token 数、待计算 token 数和恢复用 key。key 精确比较完整前文；FNV-1a 使用固定编码，并有固定测试向量和实际 store 索引的强制碰撞测试。规划不改变 LRU，也不预留缓存。设计取舍、复杂度和调用方式见[前缀设计说明](prefix.md)。

### 阶段 3：API、指标与性能基线（已完成）

明确公共 API 的数据所有权和错误行为。加入基础计数器，例如查找次数、命中次数、读写字节和淘汰字节，并提供可复现的 CPU 插入/查找/读取基准。记录数据块布局和 API 约定；日志保持可选，公共头文件不暴露内部容器。

**完成标准：**API 文档说明对象生命周期、线程安全约定和失败情况；基准输出包含配置与工作负载；CPU 单测可使用 sanitizer 运行。

**实现说明：**公共 `HostStore` 隐藏内部容器，提供 `StoreStats` 快照与重置；明确空 payload、零容量、覆盖写入和分配失败行为。插入与读取采用失败时保留缓存状态的实现，并用分配失败注入测试验证。新增 Release CPU 微基准、Debug/ASan/UBSan 预设和 CI 矩阵。库本身不输出日志。详细约定见 [API 文档](api.md)，测量方法与本机初始结果见[性能基线](benchmarks.md)。

### 阶段 4：可选 CUDA 内存与传输后端（已完成）

将 CUDA 作为可选构建功能，不让核心库依赖 CUDA。首先支持调用方设备缓冲区与 host store 之间的数据复制，再加入有上限的 pinned-host staging pool、显式 CUDA stream/event 和清楚的同步及生命周期约定。只有调用方能保证异步操作完成前缓冲区有效时，才使用异步复制。

先用生成的测试数据和校验和验证传输，再连接模型推理。GPU 缓存容量与 host 缓存容量分别配置。3090 足以验证正确性和进行本机性能实验，但单卡结果不代表生产环境的规模化表现。

**完成标准：**CUDA 测试验证 device-to-host 与 host-to-device 往返、容量限制和 staging buffer 复用；没有 CUDA 或关闭 CUDA 时，CPU 构建和测试仍然通过。

**实现说明：**新增可选 `kvdepot::cuda` 库，`CudaTransfer` 持有固定容量的单槽位 pinned pool、独立 nonblocking stream 和完成 event。显存由调用方管理，支持异步开始、显式完成/取消、跨 stream event 依赖和 host store 提交。已在 RTX 3090、CUDA Runtime 12.8 上通过实卡测试和 16 KiB 往返示例；Compute Sanitizer 报告 0 errors、0 bytes leaked。关闭 CUDA 且禁用 Toolkit 查找时，CPU 构建和测试仍通过。容量、同步、错误和析构规则见 [CUDA 设计说明](cuda.md)。

### 阶段 5：端到端演示与性能测量（已完成）

构建独立演示程序，模拟 prefill 产生 KV 数据块、设备端淘汰到 host、再恢复匹配前缀的流程。分别测量冷未命中、host 缓存命中和传输耗时。记录硬件、CUDA 版本、数据块大小、数据类型和缓冲区大小，基线可复现后再优化。

**完成标准：**一个文档化命令可运行演示并输出正确性校验与耗时；无需下载大模型即可在 3090 上复现结果。

**实现说明：**新增 `kvdepot_cache_demo` 和 `cuda-release` 预设，串联合成 KV 上传、保存到 host、真实释放旧显存、前缀规划、新显存分配和恢复。分别记录空缓存查询、host 查询及两方向传输 API 完成耗时，逐字节校验恢复内容和未命中区域。3090 上 8 项测试通过，Compute Sanitizer 报告 0 errors、0 bytes leaked；CPU-only 测试仍通过。使用方式与计时边界见[生命周期演示](lifecycle.md)，两组本机基线及原始输出见[测量结果](lifecycle-results.md)。当前不执行真实模型 prefill，也不据合成耗时声称推理加速比。

### 阶段 6：推理框架适配（限定范围内已完成）

等库的 API 稳定后，再为一个推理运行时实现范围明确的适配层。先选定具体框架和版本，再记录运行时如何提供 KV tensor，以及它的布局如何映射到本库的数据块。可以使用小型 C ABI 或框架专用桥接，避免核心库依赖大型运行时。

**完成标准：**集成测试运行短 prompt，复用缓存前缀，并在确定性设置下验证生成结果与未命中缓存时一致。适配层保持可选并固定兼容版本。

**实现说明：**固定 vLLM 0.35.0 和 uv/Python 3.11 环境，提供可选 CPU-only pybind11 绑定和外部 `KvDepotConnector`。worker 独占 C++ HostStore，将保存完成且未淘汰的全层 block 清单回传 scheduler；PyTorch 完成同步 GPU/CPU 搬运。限定单卡、单请求、FP16 Qwen2 和完整 prefill。开启 vLLM GPU prefix caching，由 scheduler 先查 GPU，本 connector 只返回超出 GPU 命中的 host token 数。在 RTX 3090 上验证 GPU 命中 48 token 且 host 无传输、GPU 命中 16 token 并由 host 补足 32 token、清空 GPU 后从 host 恢复 48 token；恢复内容逐字节一致，生成 token 与无 connector 对照一致。整块边界、全未命中和小容量淘汰场景也通过。此版本不包含异步传输优化或性能加速结论。安装、限制、设计及测试见 [vLLM 适配说明](vllm.md)。

**性能进展：**新增可控性能回放，区分冷算、GPU 命中、Host 命中和 GPU+Host。已加入 C++ 直接 buffer 写入、复用 pinned staging、低优先级 CUDA stream、按 layer event 等待、批量 HostStore 接口、单个连续 staging buffer、按 layer 合并连续 GPU block 的 H2D 提交、HostStore 快速内存索引哈希、常数级索引哈希、直接 `memcpy` 和每 block 共享 slab 保存布局。RTX 3090 的 512 token、20 次测量中，常数级索引哈希版本 Host 命中中位数为 20.74 ms，冷算为 15.15 ms，HostStore CPU 查找与拷贝累计 22.13 ms/20 次；相比早期约 55.49 ms，Host 命中降低约 63%。共享 slab 读取没有获益，但保存阶段改善。稳定指纹哈希保留，内存索引只抽样少量字段但碰撞时仍比较完整 key。GPU 正确性与淘汰场景通过。完整优化历程、指标表、测量口径和下一步计划见[性能优化分析报告](vllm-performance-report.md)，基准脚本和复现方法见 [vLLM 性能测量说明](vllm-benchmark.md)。下一步拆分完整 key equality 与 LRU 更新成本，再测量批量请求下的传输与 forward 重叠，之后引入真实数据集观察命中分布。

### 后续候选功能

只有在出现明确需求后，再考虑磁盘存储、多 GPU 或远程存储层、压缩、跨进程共享、超出初始约定的并发能力和更多框架适配。每项功能都应有可测量的使用场景，并通过小接口加入。

## 建议目录结构

```text
include/kvdepot/       公共头文件
src/                   核心实现
cuda/                  可选 CUDA 实现
examples/              可运行的小示例
tests/                 单元测试和集成测试
benchmarks/            可复现的微基准
docs/                  设计说明和路线图
CMakeLists.txt
```

初期可以从 `types`、`block_key`、`host_store` 开始，之后再加入 `cuda_transfer`。在存在多个实现之前，不要为每个概念都预先创建抽象基类。

## 工程约定

- 仅 `docs/` 下的文档使用中文；README、代码注释、程序输出、构建配置和 CI 文案统一使用英文。
- 使用含义明确的命名和小函数；通过类型与 API 签名清楚表达数据所有权。
- 公共接口保持精简，记录不变量；非显而易见的设计决定在相关代码附近解释。
- 使用 RAII 管理内存和 CUDA 资源。对预期内的失败返回明确错误，不用断言隐藏错误。
- 每加入一种行为就为它补测试，优先验证外部可观察行为，不依赖实现细节。
- 开启编译器警告并统一格式。CPU 开发流程加入 sanitizer；有条件时用 CUDA 验证工具检查 GPU 路径。
- 每个提交保持范围集中并写清楚提交信息。阶段确实完成后，再更新本文件和 README 的状态。
- CI 始终构建并测试 CPU 路径；CUDA 检查可在合适的自托管 runner 上执行，同时应便于在本地 3090 上运行。

## 推荐实现顺序

1. 建立构建和测试骨架，确保 CPU CI 正常。
2. 定义最小的 `CacheConfig`、`BlockKey` 和字节缓冲区所有权模型。
3. 实现并测试有容量限制的 host store。
4. 加入前缀匹配和请求规划。
5. 先建立性能测量基线，再加入显式 host/device 传输。

每个阶段都保持配置、构建和测试可用。这样可以一次学习和评审一个概念，并让 3090 用于后续后端验证，而不是理解核心逻辑的前置条件。
