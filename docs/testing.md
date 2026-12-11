# 本地测试指南

当前阶段只测试 CPU host store，不需要 GPU、CUDA 或模型权重。

## 环境与构建

需要 Linux、CMake 3.25 或更新版本、Make，以及支持 C++20 的编译器。在仓库根目录依次运行：

```bash
cmake --preset dev
cmake --build --preset dev --parallel
ctest --preset dev
```

`dev` 是配置、构建和测试预设的统一名称，替代原先的中文名称。构建目录仍为 `build/dev/`，无需删除已有构建目录。

成功时 CTest 输出 `100% tests passed, 0 tests failed out of 1`。这里的 1 表示一个测试可执行文件，它内部包含多个测试函数与检查点，并非只有一个断言。

## 当前验证内容

- 配置和 key 的基本有效性、key 相等性与相同 key 的哈希一致性。
- 缓存命中、未命中，传入左值 payload 后修改原数据不会改变缓存。
- 数据类型不兼容时不会命中缓存。
- 覆盖写入后的内容与容量统计。
- 读取刷新 LRU 次序，容量不足时淘汰最久未使用的数据块。
- 拒绝无效 key 和超过容量的 payload。
- 删除、重复删除及清空后的状态。

测试源码为 `tests/test_main.cpp`。目前不包含 CUDA、真实推理或性能测试。

## 查看详细结果与运行示例

```bash
ctest --preset dev --verbose
./build/dev/kvdepot_tests
./build/dev/kvdepot_demo
```

测试程序成功时输出 `All tests passed`，失败时输出检查所在文件、行号和条件，并返回非零退出码。示例正常时输出：

```text
kvdepot 0.1.0: restored 3 bytes, using 3 bytes
```

示例演示内存存取流程；数据内容和边界行为由测试程序验证。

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
