# 本地测试指南

当前阶段只测试 CPU host store，不需要 GPU、CUDA 或模型权重。

## 环境与构建

需要 Linux、CMake 3.25 或更新版本、Make，以及支持 C++20 的编译器。在仓库根目录依次运行：

```bash
cmake --preset dev
cmake --build --preset dev --parallel
ctest --preset dev
```

`dev` 是配置、构建和测试预设的统一名称。构建目录为 `build/dev/`，无需删除已有构建目录。

成功时 CTest 输出 `100% tests passed, 0 tests failed out of 2`。这里的 2 表示两个测试可执行文件，各自包含多个测试函数与检查点，并非只有两个断言。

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

目前不包含 CUDA、真实推理或性能测试。

## 查看详细结果与运行示例

```bash
ctest --preset dev --verbose
./build/dev/kvdepot_tests
./build/dev/kvdepot_prefix_tests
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

## 格式检查

安装 `clang-format` 后，在仓库根目录运行：

```bash
find include src tests examples -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format --dry-run --Werror
```

该命令只检查格式，不修改文件。GitHub Actions 也会执行 CPU 构建、测试和格式检查。
