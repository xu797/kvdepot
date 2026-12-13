# 前缀匹配与请求规划

阶段 2 的目标：给定请求的 token ID 序列，找到从开头连续命中的完整 block，告诉调用方哪些 KV 可以恢复、还有多少 token 需要计算。当前只处理从位置 0 开始的普通因果 attention 请求，不涉及 GPU 或真实模型执行。

## 为什么 key 必须包含前文

假设 block 大小是 2，两个请求分别为：

```text
A: [10, 20] [30, 40]
B: [90, 20] [30, 40]
```

第二个 block 的 token 和位置相同，但它们之前的内容不同。后续层的 KV 依赖之前 token 的 attention 结果，所以不能直接复用 A 的第二个 block 给 B。

`BlockKey` 因此增加了 `prefix_tokens`，保存当前 block 之前的全部 token；`tokens` 仍只保存当前 block 的 token。`token_start` 必须等于 `prefix_tokens.size()`。非零起点的手工 key 必须提供真实前文，缺少前文的 key 会被 `HostStore::put` 拒绝。

调用方还必须通过 `model_id` 区分权重版本、适配器、位置编码设置和 payload 布局等影响 KV 兼容性的条件。本库只能验证显式 key，不能从字节推断调用方是否提供了正确身份或真实 KV。

## 两个入口

公共接口位于 `include/kvdepot/prefix.hpp`，实现位于 `src/prefix.cpp`。

### `make_block_keys(config, tokens)`

按固定 `block_tokens` 划分输入，只为完整 block 生成 key。顺序为先 block，再 layer。例如两个完整 block、两层的顺序是 `(block 0, layer 0)`、`(block 0, layer 1)`、`(block 1, layer 0)`、`(block 1, layer 1)`。

调用方可用这些 key 将自己产生的每层 KV payload 写入 host store。函数只生成 key，不生成 KV 数据，也不写入缓存。

### `plan_prefix(store, config, tokens)`

从第一个完整 block 开始，对每一层调用 `contains`。只有所有层都命中，该 block 才算可复用；缺少任意一层就停止，不再查找后面的 block。失败 block 中已经查到的其他层 key 也不会进入最终计划。

结果 `PrefixPlan` 包含：

- `cached_tokens`：可复用的连续前缀长度，是 block 大小的整数倍。
- `uncached_tokens`：剩余 token 数，等于输入长度减去 `cached_tokens`。
- `cached_keys`：可用于 `store.get` 的 key，仍按 block、layer 顺序排列。

输入为空时返回空计划；不足一个 block 时全部未命中；尾部不完整 block 总是留待计算，即使之前曾手工存入过。配置无效时两个入口都返回 `std::nullopt`，区别于正常未命中。内存分配失败仍可能抛出标准异常。

## 哈希与精确匹配

`stable_block_hash` 返回固定的 64 位 FNV-1a。编码顺序为版本号 `1`、模型字符串长度和字节、dtype、KV head 数、head dimension、block 大小、layer index、token 起点、当前 tokens、前文 tokens。所有数值按 8 字节小端编码；每段 token 序列先编码长度，每个 token 先转为 `uint32_t` 再编码。当前 dtype 编码依次为 float32=0、float16=1、bfloat16=2。

`stable_block_hash` 只用于需要可复现结果的指纹；HostStore 的默认内存索引使用单独的快速混合哈希，避免每次查找都按稳定编码逐字节处理长 token 前缀。两者都只用于索引分桶，最终匹配比较所有字段和完整 token 序列。测试给 `HostStore` 注入恒为 0 的哈希函数，迫使所有 key 碰撞，验证不同前文的数据仍可共存、读取和删除。它们都不是密码学哈希，也不是持久化存储格式；索引返回值在 32 位平台会截断为 `size_t`，但完整比较仍保证碰撞安全。

## 生命周期与当前限制

- 接口按单线程使用。规划不读取 payload、不刷新 LRU，也不阻止淘汰；阶段 3 起，每次 `contains` 会记录到 store 的查询统计，因此同一 store 的 `const` 查询也不能并发执行。调用方恢复时仍需检查 `get` 是否成功，发生变化后可以重新规划。
- `max_bytes` 是配置中的容量建议，实际容量由 `HostStore` 构造参数决定；它不参与缓存身份。容量只计算 payload，不包括 key、容器和查询计划的内存。
- 为了让依赖关系容易理解，每个 key 都复制完整前文。长度为 N、block 大小为 B、层数为 L 时，全部 key 的 token 存储量约为 O(L × N² / B)，构造与哈希也有对应开销。当前实现适合学习和小规模验证，尚未优化长上下文内存。
- 后续可在保持碰撞安全的前提下引入共享前缀结构；当前不使用只有哈希、无法精确比较的前文标识。
- 全部 KV 命中不代表真实生成已准备好 logits。后续框架适配需要处理最后一个 token 的重算或其他恢复策略，当前规划只描述 KV 可用性。

建议阅读顺序：`types.hpp` → `src/types.cpp` → `prefix.hpp` → `src/prefix.cpp` → `examples/prefix.cpp` → `tests/prefix_test.cpp`。
