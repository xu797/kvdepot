# CPU 缓存 API 约定

阶段 3 保持核心库不依赖 CUDA、推理框架或日志库。公共入口位于 `include/kvdepot/`；`HostStore` 通过私有实现对象管理 LRU 链表与哈希索引，公共头文件不再声明这些内部容器。

## 所有权、生命周期与线程安全

- `BlockKey`、`ByteBuffer`、`PrefixPlan` 和 `StoreStats` 都是值类型，自己拥有数据；返回的 key、payload 和统计快照不引用缓存内部内存。
- `put(key, payload)` 按值接收参数。传左值会复制，传 `std::move` 可转移所有权。即使随后拒绝写入，调用方传入的右值也可能已经被移走，不能假设其内容仍然存在。
- `get(key)` 命中时返回独立的 payload 副本。修改或销毁该副本不影响缓存；清空或销毁缓存也不影响之前返回的副本。
- `HostStore` 不允许复制或移动；析构自动释放资源。独立的 store 可由不同线程分别使用，但同一个 store 的所有访问都需要调用方串行化或在外部加锁。`contains` 虽然是 `const`，也会更新统计，不能并发调用。
- 库不会主动写 stdout/stderr。调用方自行读取统计并决定是否记录日志；示例和基准的打印属于应用层。

## 存取和错误行为

| 操作 | 正常结果 | LRU / 统计影响 | 失败约定 |
| --- | --- | --- | --- |
| 构造 | 创建空 store | 统计为零 | 分配失败抛出 `std::bad_alloc` |
| `put` | `inserted` 或 `replaced` | 新条目/被替换条目成为最近使用；按需淘汰 | 按下述次序返回拒绝状态；分配异常时缓存状态保持不变 |
| `get` | 命中返回副本，未命中返回 `nullopt` | 命中且复制成功才刷新 LRU；记录一次查询 | 分配异常时不改变内容、LRU 或统计 |
| `contains` | 返回是否存在完全相同的 key | 不刷新 LRU，记录一次查询 | 不分配 payload；不抛异常 |
| `erase` | 删除成功为 `true`，不存在为 `false` | 不计为容量淘汰；累计统计不变 | 不抛异常 |
| `clear` | 删除全部条目并归零当前占用 | 保留累计统计 | 不抛异常 |
| `stats` | 返回统计快照 | 不变 | 不抛异常 |
| `reset_stats` | 所有累计计数归零 | 不改变内容、当前占用或 LRU | 不抛异常 |

`put` 拒绝检查顺序：

1. key 无效：`rejected_invalid_key`。
2. payload 为空：`rejected_empty_payload`。
3. payload 大于总容量：`rejected_too_large`。

拒绝时只有 `rejections` 增加，现有条目及 LRU 不变。容量为 0 的 store 合法，但无法写入非空数据；空 payload 也不接受，避免以零字节条目绕过 payload 容量限制。覆盖写入会用新 payload 替换旧值，按新大小计算占用；替换值过大或无效时，旧值保留。

分配异常包括参数复制和内部容器分配失败。实现先完成新节点和索引分配，再淘汰旧数据；插入索引失败会回滚新节点。这样调用方捕获异常后，仍可使用原缓存。调用方自身已被移动的参数不属于这个保证。

哈希覆盖函数仅用于测试或明确的定制场景，必须稳定、不抛异常，并让相等 key 得到相等哈希。默认使用稳定哈希加完整 key 比较；不能使用随时间变化的哈希函数。

## 数据块与布局

一个 key 表示某一层、某一位置的 token block。匹配包含 `model_id`、dtype、KV head 数、head dimension、block 大小、层编号、token 起点、当前 token 和完整前文。前文长度必须与起点相等；token 序列非空且不超过 block 大小，形状字段必须为正，dtype 必须受支持。

`HostStore` 将 payload 视为不透明的非空字节串，**不验证 payload 字节数、张量排列或真实 KV 内容**。`CacheConfig` 用于生成 key 和规划前缀，不绑定 store；构造 `HostStore` 时的容量才是实际限制，且只统计 payload 的 `size()`，不包含 key、容器、分配器开销、返回副本或临时复制。原子提交新条目时，内存峰值也可能超过该 payload 限额，所以它不是进程内存上限。

为了将来接入 CUDA，可采用如下约定作为单层数据布局示例：

```text
[K or V = 2][tokens = T][kv_heads = H][head_dim = D]
```

按连续行主序排列，`head_dim` 变化最快，先存 K 再存 V。FP16/BF16 每元素 2 字节，FP32 每元素 4 字节；完整 block 的字节数为 `2 × T × H × D × element_bytes`。例如 T=16、H=4、D=64、FP16 时是 16384 字节。本阶段只记录此约定，不强制采用，也不实现布局转换。

调用方必须为不同权重版本、适配器、位置编码配置以及不兼容布局使用不同 `model_id`。目前没有自动模型指纹，也不推断 key 是否描述了正确的真实模型。

## 统计口径

| 字段 | 含义 |
| --- | --- |
| `lookups` | 已完成的 `contains` 和 `get` 次数 |
| `hits` / `misses` | 上述查询的命中 / 未命中次数 |
| `inserts` | 成功写入新 key 的次数 |
| `replacements` | 成功替换已有 key 的次数 |
| `rejections` | `put` 返回三种拒绝状态的总次数 |
| `bytes_written` | 成功插入和替换的新 payload 字节数之和，替换统计完整新值，不是大小差值 |
| `bytes_read` | 成功 `get` 返回副本的字节数之和；`contains` 不增加此项 |
| `evictions` / `bytes_evicted` | 因容量不足而淘汰的条目数 / payload 字节数 |

所有累计字段为 `uint64_t`，达到最大值后饱和，不会绕回零。未饱和时 `lookups = hits + misses`；命中率为 `hits / lookups`，分母为 0 时没有命中率。`size()` 和 `bytes_used()` 是当前状态，不是累计值。

`plan_prefix` 内部每调用一次 `contains` 都计为一次查询，包括最终未能凑齐全部层的 block 中已命中的层。因此指标反映的是 **block-layer 查询命中率**，不是请求命中率或可复用 token 比例。规划不读取 payload，不改变 LRU。若规划中途发生分配异常，已经完成的查询仍保留统计，但缓存内容不变。

用法示例：

```cpp
kvdepot::HostStore store(1024);
const kvdepot::BlockKey key{
    "demo-model/layout-v1", kvdepot::DataType::float16, 1, 1, 1, 0, 0, {42}, {}};
const kvdepot::ByteBuffer payload(4, std::byte{0});
const auto status = store.put(key, payload);
const auto restored = store.get(key);
const auto stats = store.stats();
// stats.inserts == 1, stats.hits == 1, stats.bytes_read == 4
```

前缀规划的边界和快照语义见[前缀设计说明](prefix.md)。分配失败注入与统计测试位于 `tests/host_store_contract_test.cpp`。
