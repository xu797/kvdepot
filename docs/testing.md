# 本地测试指南

阶段 6 使用独立 uv 环境提供 CPU Python 绑定测试和真实 vLLM 缓存复用测试，构建及运行命令见 [vLLM 适配与验证](vllm.md)。`baseline.py` 检查无 connector 的推理；`validate.py` 对比无缓存、host 复用和淘汰场景。GPU 集成测试不属于默认 CTest；CPU 绑定测试有独立 CI job。

性能测量使用独立的 [vLLM 性能测量说明](vllm-benchmark.md) 和 `integrations/vllm/benchmark.py`，不使用逐字节恢复校验，也不把引擎启动、预热和缓存重置计入请求时间。

默认预设测试 CPU host store，不需要 GPU、CUDA 或模型权重。阶段 4 新增可选 CUDA 预设，用真实 GPU 验证传输。

## 环境与构建

需要 Linux、CMake 3.25 或更新版本、Make，以及支持 C++20 的编译器。在仓库根目录依次运行：

```bash
cmake --preset dev
cmake --build --preset dev --parallel
ctest --preset dev
```

`dev` 是配置、构建和测试预设的统一名称。构建目录为 `build/dev/`，无需删除已有构建目录。

成功时 CTest 输出 `100% tests passed, 0 tests failed out of 3`。这里的 3 表示三个测试可执行文件，各自包含多个测试函数与检查点，并非只有三个断言。

## 当前验证内容

- 配置和 key 的基本有效性、key 相等性与相同 key 的哈希一致性。
- 缓存命中、未命中，传入左值 payload 后修改原数据不会改变缓存。
- 数据类型不兼容时不会命中缓存。
- 覆盖写入后的内容与容量统计。
- 读取刷新 LRU 次序，容量不足时淘汰最久未使用的数据块。
- 拒绝无效 key 和超过容量的 payload。
- 删除、重复删除及清空后的状态。

以上测试源码为 `tests/test_main.cpp`。阶段 2 增加了 `tests/prefix_test.cpp`，包含 8 组测试：

- 固定 block 边界、逐层 key 顺序、空输入与不足一个 block 的请求。
- 完整命中、共享前缀和不完整尾块（即使已存入也不复用尾块）。
- 不同位置、不同层缺失时在首个不完整 block 停止，不跳过缺口。
- 当前 block 相同而前文不同不能复用；强制所有 key 哈希碰撞后，存取和删除仍按完整 key 区分。
- 模型身份、dtype、KV 形状、block 大小不同或缺少某层时不能复用。
- 无效配置、字段超出 key 可表达范围、token 起点与前文长度不一致时拒绝处理。
- 固定哈希测试向量，防止稳定编码被意外修改。
- 规划不改变 LRU；规划之后的淘汰仍可使恢复 key 未命中。

阶段 3 增加 `tests/host_store_contract_test.cpp`，验证累计统计和重置、主动删除不计淘汰、零容量与空 payload、覆盖写入拒绝后的 LRU、返回数据独立所有权、前缀查询的统计口径，以及内存分配失败时保留原缓存状态。故障注入只存在于该独立测试程序中，不为生产库增加 allocator 开关。

开发预设不包含性能测量；Release 预设另外运行基准小工作负载和非法参数检查。CUDA 测试通过独立预设启用，目前仍不包含真实推理测试。

## 查看详细结果与运行示例

```bash
ctest --preset dev --verbose
./build/dev/kvdepot_tests
./build/dev/kvdepot_prefix_tests
./build/dev/kvdepot_contract_tests
./build/dev/kvdepot_demo
./build/dev/kvdepot_prefix_demo
```

测试程序成功时输出 `All tests passed`，失败时输出检查所在文件、行号和条件，并返回非零退出码。示例正常时输出：

```text
kvdepot 0.1.0: restored 3 bytes, using 3 bytes
```

示例演示内存存取流程；数据内容和边界行为由测试程序验证。

前缀示例先缓存 `[10, 20, 30, 40]`，每个 block 有 2 个 token、每个请求有 2 层。四个请求的预期规划如下：

| 请求 | 缓存 token | 待计算 token | 恢复 key 数 |
| --- | ---: | ---: | ---: |
| `[10, 20, 30, 40]` | 4 | 0 | 4 |
| `[10, 20, 30, 40, 50]` | 4 | 1 | 4 |
| `[10, 20, 99, 40]` | 2 | 2 | 2 |
| `[90, 20, 30, 40]` | 0 | 4 | 0 |

只运行前缀测试并显示逐组结果：

```bash
ctest --preset dev -R kvdepot_prefix_tests --verbose
```

修改 C++ 代码后，先重新构建再运行 CTest；CTest 本身不会编译代码：

```bash
cmake --build --preset dev --parallel
ctest --preset dev
```

## 内存与未定义行为检查

GCC 或 Clang 环境使用独立的 `sanitize` 构建目录：

```bash
cmake --preset sanitize
cmake --build --preset sanitize --parallel
ctest --preset sanitize
```

该预设开启 AddressSanitizer、UndefinedBehaviorSanitizer 和 frame pointer，CTest 环境开启泄漏检查并遇到错误即失败。不要将 sanitizer 耗时作为性能基线。如果运行环境使用 ptrace，LeakSanitizer 可能报告环境不受支持；应在没有该限制的本机终端运行，不能将这类工具失败当成检查通过。

## Release 和基准检查

```bash
cmake --preset release
cmake --build --preset release --parallel
ctest --preset release
```

预期 5 项通过：三套行为测试，以及基准小负载和非法参数测试。基准 smoke test 检查数据校验与流程，不限制运行时间；非法参数测试要求程序返回非零退出码。

完整测量命令与结果解释见[性能基线](benchmarks.md)。

## 格式检查

安装 `clang-format-18` 后，在仓库根目录运行：

```bash
find include src cuda tests examples benchmarks bindings -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format-18 --dry-run --Werror
```

该命令只检查格式，不修改文件。GitHub Actions 执行 dev、sanitize、release 三套 CPU 构建/测试，以及同版本工具的格式检查。

## CUDA 传输测试

需要 CUDA Toolkit、可访问的 NVIDIA GPU 和工作正常的驱动。命令：

```bash
cmake --preset cuda
cmake --build --preset cuda --parallel
ctest --preset cuda --verbose
./build/cuda/kvdepot_cuda_demo
```

阶段 5 起默认预期 8 项通过：三套 CPU 行为测试、`kvdepot_cuda_tests`、三个生命周期场景和一个非法参数检查。CUDA 后端测试打印 GPU、Runtime/Driver 版本以及四组检查结果。只运行 GPU 部分可用 `ctest --preset cuda -L cuda --verbose`。无 GPU 时测试会失败，不会静默 skip。

本机多 Toolkit 环境可在配置命令末尾加 `-DCUDAToolkit_ROOT=/usr/local/cuda-12.8`。示例应输出 `restored_bytes=16384`、`pinned_capacity=16384`、`host_bytes=16384` 和 `validation=passed`。

CUDA 内存检查命令：

```bash
/usr/local/cuda-12.8/bin/compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build/cuda/kvdepot_cuda_tests
```

请按自己的 Toolkit 路径调整。若受限环境隐藏了设备节点，应在可访问 GPU 的正常终端执行；只看到 CUDA 编译成功不能代替实卡测试。设计、同步规则和覆盖范围见 [CUDA 说明](cuda.md)。

## 端到端生命周期测试

```bash
cmake --preset cuda-release -DCUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake --build --preset cuda-release --parallel
ctest --preset cuda-release
./build/cuda-release/kvdepot_cache_demo
```

`cuda-release` 使用 Release 构建，默认同样有 8 项测试。新增生命周期测试检查共享前缀、无尾部的完整命中、完全未命中、无效 block 大小，涵盖真实释放旧显存、重新分配、恢复字节正确性与未命中区域保持不变。

只运行生命周期 GPU 场景：`ctest --preset cuda-release -L lifecycle --verbose`。使用 `--help` 查看演示参数，默认输出三轮耗时和 `validation=passed`。测量范围与结果解释见[生命周期说明](lifecycle.md)。
