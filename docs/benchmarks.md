# CPU 性能基线

本页记录阶段 3 的 CPU 微基准。阶段 5 的 GPU/host 端到端流程与独立计时见[生命周期演示](lifecycle.md)及[实测结果](lifecycle-results.md)。

阶段 3 提供单线程 host store 微基准，分别测量插入、命中查询、未命中查询与读取副本。不需要 GPU、CUDA 或模型权重；这些结果不表示推理速度或 PCIe 带宽。

## 构建和运行

```bash
cmake --preset release
cmake --build --preset release --parallel
ctest --preset release
./build/release/kvdepot_host_bench --blocks 128 --payload-bytes 16384 --iterations 10000 --rounds 3 --seed 42
```

以上参数也都是默认值。`--help` 显示用法；未知参数、缺失参数、负数、无效整数、零工作量或会使容量/计数溢出的参数返回非零退出码。参数过大导致内存分配失败时同样输出错误并退出。

## 工作负载与计时范围

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `--blocks` | 128 | 每轮插入的不同 key 数 |
| `--payload-bytes` | 16384 | 每个 key 对应的 payload 字节数 |
| `--iterations` | 10000 | 每轮每个查询/读取阶段的操作次数 |
| `--rounds` | 3 | 完整实验重复次数 |
| `--seed` | 42 | `mt19937` 种子，可设为 0 |

key 表示独立请求的第一个 block：16 个 token、layer 0、FP16、4 个 KV head、head dimension 64，前文为空。默认 payload 大小与文档中的布局示例一致，但调整 payload 大小时仍作为原始字节传输，不模拟模型。这样测量 host store 自身，而不把完整前文的二次方构造开销混进来；长上下文规划需要另行测量。

payload 和随机访问顺序在计时前生成，固定种子和参数产生相同工作负载。访问下标使用 `mt19937()` 对 block 数取模，可能存在轻微取模偏差，但算法和序列固定。容量恰好容纳全部 payload，无淘汰。

- `insert`：每轮使用新 store，顺序插入全部 key。包括 key/payload 左值复制和内部节点分配，不包括构造 store、生成输入或销毁 store。没有单独的插入预热，因此第一轮可能受分配器和页状态影响。
- 每轮插入后，对所有 key 做一次 `contains` 和 `get`，完整验证 payload 并预热；这部分不计时。
- `contains_hit`：按固定随机顺序查询已有 key，预期全命中。
- `contains_miss`：访问顺序相同，但使用不同模型身份，预期全未命中。
- `get_copy`：按相同随机顺序读取副本，包括内存分配、复制、LRU 更新及每次副本销毁。计时循环校验返回大小并累加首尾字节校验和。

使用 `steady_clock` 累计各轮耗时，`ns_per_op` 是总耗时除以总操作数，不是延迟分位数。操作本身的统计开销、循环和结果检查包含在测量中。`payload_MiB_per_s` 只计算成功读写的 payload 字节，不包含 key；查询不复制 payload，因此该列为 0。

输出包含项目版本、编译器、构建类型、指针位宽、CPU 型号、硬件线程数、全部参数、预热方式、工作负载与统计校验结果。当前 Linux 从 `/proc/cpuinfo` 读取 CPU 型号，不可用时显示 `unavailable`。

## 本机初始结果

本次阶段 3 验证环境：AMD Ryzen 7 5800X、GCC 11.4.0、64 位 Release 构建。运行上面的默认参数，128 个 block、每块 16 KiB、总 payload 2 MiB，3 轮结果如下：

| 操作 | 总次数 | 平均 ns/op | payload MiB/s |
| --- | ---: | ---: | ---: |
| 插入 | 384 | 3073.63 | 5083.57 |
| 命中查询 | 30000 | 153.32 | 0 |
| 未命中查询 | 30000 | 182.75 | 0 |
| 读取副本 | 30000 | 511.44 | 30550.89 |

校验和为 `4530000`，所有数据验证通过。该表是一次本机观测，2 MiB 的工作集可能受 CPU cache 影响，不能解释成 DRAM 极限带宽，也不是跨机器性能承诺。

比较实现时，应在同一机器使用相同编译器、编译选项和参数，多次运行并保留原始输出，例如：

```bash
./build/release/kvdepot_host_bench --blocks 128 --payload-bytes 16384 --iterations 10000 --rounds 10 --seed 42 > build/release/baseline.txt
```

记录当前 Git commit、未提交修改、系统负载、编译参数以及原始输出；本次初始结果对应阶段 3 工作区实现。不要用 Debug 或 sanitizer 构建数据与 Release 数据直接比较。CI 只检查基准能运行、数据正确和拒绝非法参数，不设置耗时阈值。
