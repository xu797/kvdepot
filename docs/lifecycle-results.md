# 生命周期初始实测结果

本机 RTX 3090、AMD Ryzen 7 5800X、GCC 11.4.0、CUDA Runtime 12.8，Release 构建。以下数据来自阶段 5 工作区，基于提交 `944b015e1de49a27d8fdf611fed4d9b274775658` 加本阶段尚未提交的实现；并非该基础提交本身的测量结果。

每组先执行一轮完整预热，再测量三轮。以下表格取逐轮 wall time 的中位数（ms），原始数据保留在后面。两组都使用 8 个原始 block、复用前 4 个 block、4 层、4 个 KV head、head dimension 64，额外尾部 3 个 token。

| 每块 token 数 | 每层 block 字节 | 空缓存查询 ms | host 前缀查询 ms | D2H + host put ms | host get + H2D ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16384 | 0.000560 | 0.007090 | 0.274514 | 0.132697 |
| 64 | 65536 | 0.000800 | 0.016300 | 0.575839 | 0.208066 |

16-token 组每轮保存 512 KiB、恢复 256 KiB；64-token 组保存 2 MiB、恢复 1 MiB。较大 block 的有效吞吐更高，但也改变了总 token 数、payload 总量和 key 哈希开销，不能将这两组直接解释为纯 PCIe 带宽对比。只有三轮，尚不足以得出稳定分位数或普遍性能结论。

所有轮次均逐字节与 checksum 验证通过。Compute Sanitizer 对默认工作负载（一轮测量加一轮预热）报告 `0 errors`、`0 bytes leaked`；sanitizer 下的耗时不纳入此基线。

冷未命中仅测查询，不包含实际模型计算；host 查询命中更多 key，因此可能更慢。完整方法和限制见[测量说明](lifecycle.md)。

## block_tokens=16 原始输出

命令：

```bash
./build/cuda-release/kvdepot_cache_demo
```

```text
demo=cache_lifecycle version=0.1.0 compiler=GNU-11.4.0 build=Release
gpu=NVIDIA GeForce RTX 3090 gpu_memory_bytes=25286672384 cuda_runtime=12080 cuda_driver=13000
cpu= AMD Ryzen 7 5800X 8-Core Processor
blocks=8 reuse_blocks=4 block_tokens=16 suffix_tokens=3 layers=4 kv_heads=4 head_dim=64 dtype=float16 rounds=3
block_layer_bytes=16384 host_capacity_bytes=524288 source_gpu_bytes=524288 destination_gpu_bytes=536576 pinned_capacity_bytes=16384
timing=steady_clock_completed_api_wall_time transfers=serialized_single_slot
warmup=one_full_unreported_round synthetic_prefill=cpu_bytes_plus_upload
source_free=before_destination_allocation validation=outside_timed_phases
warmup_validation=passed
round=0 phase=cold_miss_plan wall_ms=0.000540 bytes=0
round=0 phase=simulated_prefill wall_ms=0.701496 bytes=0
round=0 phase=save_d2h_and_host_put wall_ms=0.273595 bytes=524288 effective_MiB_per_s=1827.518778
round=0 phase=release_gpu_kv wall_ms=0.045719 bytes=0
round=0 phase=host_prefix_plan wall_ms=0.007090 bytes=0
round=0 phase=allocate_and_initialize_destination wall_ms=0.065888 bytes=0
round=0 phase=restore_host_get_and_h2d wall_ms=0.131558 bytes=262144 effective_MiB_per_s=1900.302528
round=0 cached_tokens=64 uncached_tokens=67 restore_keys=16 checksum=6989276498457077272 suffix_untouched=true validation=passed
round=1 phase=cold_miss_plan wall_ms=0.000600 bytes=0
round=1 phase=simulated_prefill wall_ms=0.768075 bytes=0
round=1 phase=save_d2h_and_host_put wall_ms=0.274514 bytes=524288 effective_MiB_per_s=1821.400730
round=1 phase=release_gpu_kv wall_ms=0.046460 bytes=0
round=1 phase=host_prefix_plan wall_ms=0.007219 bytes=0
round=1 phase=allocate_and_initialize_destination wall_ms=0.066569 bytes=0
round=1 phase=restore_host_get_and_h2d wall_ms=0.134097 bytes=262144 effective_MiB_per_s=1864.322095
round=1 cached_tokens=64 uncached_tokens=67 restore_keys=16 checksum=6989276498457077272 suffix_untouched=true validation=passed
round=2 phase=cold_miss_plan wall_ms=0.000560 bytes=0
round=2 phase=simulated_prefill wall_ms=0.764205 bytes=0
round=2 phase=save_d2h_and_host_put wall_ms=0.285144 bytes=524288 effective_MiB_per_s=1753.499986
round=2 phase=release_gpu_kv wall_ms=0.045789 bytes=0
round=2 phase=host_prefix_plan wall_ms=0.006960 bytes=0
round=2 phase=allocate_and_initialize_destination wall_ms=0.065329 bytes=0
round=2 phase=restore_host_get_and_h2d wall_ms=0.132697 bytes=262144 effective_MiB_per_s=1883.991349
round=2 cached_tokens=64 uncached_tokens=67 restore_keys=16 checksum=6989276498457077272 suffix_untouched=true validation=passed
```

## block_tokens=64 原始输出

命令：

```bash
./build/cuda-release/kvdepot_cache_demo --block-tokens 64
```

```text
demo=cache_lifecycle version=0.1.0 compiler=GNU-11.4.0 build=Release
gpu=NVIDIA GeForce RTX 3090 gpu_memory_bytes=25286672384 cuda_runtime=12080 cuda_driver=13000
cpu= AMD Ryzen 7 5800X 8-Core Processor
blocks=8 reuse_blocks=4 block_tokens=64 suffix_tokens=3 layers=4 kv_heads=4 head_dim=64 dtype=float16 rounds=3
block_layer_bytes=65536 host_capacity_bytes=2097152 source_gpu_bytes=2097152 destination_gpu_bytes=2109440 pinned_capacity_bytes=65536
timing=steady_clock_completed_api_wall_time transfers=serialized_single_slot
warmup=one_full_unreported_round synthetic_prefill=cpu_bytes_plus_upload
source_free=before_destination_allocation validation=outside_timed_phases
warmup_validation=passed
round=0 phase=cold_miss_plan wall_ms=0.000790 bytes=0
round=0 phase=simulated_prefill wall_ms=3.398653 bytes=0
round=0 phase=save_d2h_and_host_put wall_ms=0.588908 bytes=2097152 effective_MiB_per_s=3396.116202
round=0 phase=release_gpu_kv wall_ms=0.050619 bytes=0
round=0 phase=host_prefix_plan wall_ms=0.016300 bytes=0
round=0 phase=allocate_and_initialize_destination wall_ms=0.069149 bytes=0
round=0 phase=restore_host_get_and_h2d wall_ms=0.214225 bytes=1048576 effective_MiB_per_s=4667.989264
round=0 cached_tokens=256 uncached_tokens=259 restore_keys=16 checksum=12409939968051397068 suffix_untouched=true validation=passed
round=1 phase=cold_miss_plan wall_ms=0.000800 bytes=0
round=1 phase=simulated_prefill wall_ms=2.269936 bytes=0
round=1 phase=save_d2h_and_host_put wall_ms=0.561169 bytes=2097152 effective_MiB_per_s=3563.988745
round=1 phase=release_gpu_kv wall_ms=0.047499 bytes=0
round=1 phase=host_prefix_plan wall_ms=0.016300 bytes=0
round=1 phase=allocate_and_initialize_destination wall_ms=0.068908 bytes=0
round=1 phase=restore_host_get_and_h2d wall_ms=0.208066 bytes=1048576 effective_MiB_per_s=4806.167274
round=1 cached_tokens=256 uncached_tokens=259 restore_keys=16 checksum=12409939968051397068 suffix_untouched=true validation=passed
round=2 phase=cold_miss_plan wall_ms=0.001080 bytes=0
round=2 phase=simulated_prefill wall_ms=2.321074 bytes=0
round=2 phase=save_d2h_and_host_put wall_ms=0.575839 bytes=2097152 effective_MiB_per_s=3473.193028
round=2 phase=release_gpu_kv wall_ms=0.048919 bytes=0
round=2 phase=host_prefix_plan wall_ms=0.016540 bytes=0
round=2 phase=allocate_and_initialize_destination wall_ms=0.069918 bytes=0
round=2 phase=restore_host_get_and_h2d wall_ms=0.190626 bytes=1048576 effective_MiB_per_s=5245.874120
round=2 cached_tokens=256 uncached_tokens=259 restore_keys=16 checksum=12409939968051397068 suffix_untouched=true validation=passed
```
