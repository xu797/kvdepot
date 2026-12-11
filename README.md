# kvdepot

`kvdepot` 是一个用于学习和实践 LLM KV cache 存取与复用的 C++ 项目。项目从易于理解和测试的单机实现开始，再逐步加入 CUDA 数据传输和推理框架适配。

本项目借鉴 LMCache 的核心思路，但不是 LMCache 的完整替代品。首个目标是把 KV 数据组织成可复用的数据块，按模型上下文和 token 前缀识别缓存，并在 host 与 GPU 内存之间搬运数据。

## 开发状态

阶段 0：项目骨架。核心库、示例、测试、构建配置和 CI 已建立；缓存逻辑尚未实现。

## 构建和测试

要求 CMake 3.25 或更新版本，以及支持 C++20 的编译器。CPU 构建不依赖 CUDA 或第三方测试框架。

```bash
cmake --preset 开发
cmake --build --preset 开发
ctest --preset 开发
```

运行最小示例：

```bash
./build/dev/kvdepot_demo
```

格式检查需要安装 `clang-format`：

```bash
find include src tests examples -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \\
  | xargs -0 clang-format --dry-run --Werror
```

## 计划

查看[开发路线图](docs/roadmap.md)，了解阶段划分、验收条件和工程约定。
