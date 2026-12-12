# kvdepot

`kvdepot` is an educational C++ project for storing and reusing LLM KV cache data. It starts with a small, testable implementation on a single machine, with CUDA transfers and inference framework adapters planned for later stages.

Inspired by LMCache, the project aims to organize KV data into reusable blocks, identify cached blocks by model context and token prefix, and transfer data between host and GPU memory. It is not a drop-in LMCache replacement.

## Development status

Stage 4: an optional CUDA backend saves caller-owned device buffers to the CPU host store and restores them through a bounded, reusable pinned staging slot. It provides explicit stream/event ordering and completion semantics. The core retains prefix planning, LRU eviction, statistics, CPU benchmarks, and sanitizer presets. Inference framework adapters are not implemented yet.

## Build and test

On Linux, use CMake 3.25 or newer, Make, and a compiler with C++20 support. The CPU build requires neither CUDA nor a third-party test framework. Run these commands from the repository root:

```bash
cmake --preset dev
cmake --build --preset dev --parallel
ctest --preset dev
```

CTest runs three executables: `kvdepot_tests` covers storage, `kvdepot_prefix_tests` covers prefix planning, and `kvdepot_contract_tests` covers statistics, ownership, rejection, and allocation failures. For detailed output, run `ctest --preset dev --verbose`.

Run memory and undefined-behavior checks with GCC or Clang:

```bash
cmake --preset sanitize
cmake --build --preset sanitize --parallel
ctest --preset sanitize
```

Build and run the CPU benchmark in Release mode:

```bash
cmake --preset release
cmake --build --preset release --parallel
ctest --preset release
./build/release/kvdepot_host_bench --blocks 128 --payload-bytes 16384 --iterations 10000 --rounds 3 --seed 42
```

The benchmark reports configuration, hardware/compiler details, and separate insert, hit, miss, and copy-read measurements. The Release test suite also includes benchmark smoke and invalid-input checks; CI does not enforce timing thresholds.

Run the host store example:

```bash
./build/dev/kvdepot_demo
```

The example stores a small block in memory, retrieves it, and prints its size.

Run the prefix planning example:

```bash
./build/dev/kvdepot_prefix_demo
```

It demonstrates full hits, partial tails, shared prefixes, and changed context using synthetic payloads. Planning checks membership without changing LRU order; callers must still handle a miss when restoring data after eviction.

Formatting checks use `clang-format-18`:

```bash
find include src cuda tests examples benchmarks -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format-18 --dry-run --Werror
```

## Documentation

See the [roadmap](docs/roadmap.md), [API contracts](docs/api.md), [prefix design](docs/prefix.md), [testing guide](docs/testing.md), [CPU benchmarks](docs/benchmarks.md), and [CUDA design](docs/cuda.md). Documents under `docs/` are written in Chinese; all other repository content uses English.

## Optional CUDA backend

CUDA is disabled by default. With a CUDA Toolkit and a visible NVIDIA GPU:

```bash
cmake --preset cuda
cmake --build --preset cuda --parallel
ctest --preset cuda --verbose
./build/cuda/kvdepot_cuda_demo
```

Use `-DCUDAToolkit_ROOT=/path/to/cuda` when multiple Toolkits are installed. Link `kvdepot::cuda` and include `kvdepot/cuda_transfer.hpp` for GPU transfers; `kvdepot::kvdepot` has no CUDA dependency. CUDA tests require a working device and fail rather than silently skip when one is unavailable.

Each transfer object owns one pinned slot and allows one in-flight operation. Device memory remains caller-owned and must stay valid until completion. Cross-stream producers and consumers must use explicit events or synchronization. The example validates a synthetic 16 KiB round trip, without a model or inference workload.
