<p align="center">
  <img src="assets/kvdepot-icon.svg" alt="kvdepot icon" width="128" height="128">
</p>

<h1 align="center">kvdepot</h1>

<p align="center">
  A small, educational C++ KV cache store for LLM inference.
</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-2f6feb.svg"></a>
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C.svg?logo=cplusplus&logoColor=white">
  <img alt="Optional CUDA" src="https://img.shields.io/badge/CUDA-optional-76B900.svg?logo=nvidia&logoColor=white">
</p>

---

`kvdepot` is an educational C++ project for storing and reusing LLM KV cache data. It provides a small, testable CPU store, optional CUDA transfers, and an experimental vLLM adapter for a single GPU.

Inspired by LMCache, the project aims to organize KV data into reusable blocks, identify cached blocks by model context and token prefix, and transfer data between host and GPU memory. It is not a drop-in LMCache replacement.

## Development status

Stage 6: an optional CPU-only Python binding connects the C++ HostStore to vLLM 0.35.0. The adapter supports synchronous, single-request FP16 Qwen2 inference and uses vLLM's GPU prefix cache before restoring a longer suffix from host KV. GPU hit priority, combined GPU and host hits, host-only fallback, and eviction have been verified on an RTX 3090. The core retains prefix planning, LRU eviction, statistics, CPU benchmarks, sanitizer presets, and the standalone CUDA lifecycle demo. The adapter uses PyTorch for synchronous transfers; it is a correctness-first implementation without inference speedup claims.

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
find include src cuda tests examples benchmarks bindings -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format -i
```

## Documentation

See the [roadmap](docs/roadmap.md), [API contracts](docs/api.md), [prefix design](docs/prefix.md), [testing guide](docs/testing.md), [CPU benchmarks](docs/benchmarks.md), [CUDA design](docs/cuda.md), and [lifecycle measurements](docs/lifecycle.md). Documents under `docs/` are written in Chinese; all other repository content uses English.

Measure the current vLLM cache paths with a controlled local workload:

```bash
export PYTHONPATH="$PWD/build/python:$PWD/integrations/vllm"
.venv/bin/python integrations/vllm/benchmark.py \
  --model /absolute/path/to/Qwen2.5-0.5B-Instruct \
  --prompt-tokens 53 --repeats 5
```

This reports cold recompute, GPU hit, host hit, and GPU-plus-host latency. See the [vLLM performance guide](docs/vllm-benchmark.md) for timing boundaries and interpretation.

## Optional vLLM baseline

Stage 6 starts with an isolated Linux x86_64, Python 3.11 environment pinned to vLLM 0.35.0. Install the optional dependencies with uv, then run a local Qwen2.5-0.5B-Instruct snapshot:

```bash
UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2 \
uv sync --locked --group vllm --cache-dir .cache/uv
.venv/bin/python integrations/vllm/baseline.py \
  --model /absolute/path/to/Qwen2.5-0.5B-Instruct
```

The offline baseline checks identical token IDs across two greedy generations with vLLM prefix caching disabled. Results are written to `build/vllm/baseline.json`. It requires a visible NVIDIA GPU and complete local model files.

Build the C++ binding and validate actual host reuse:

```bash
cmake -S . -B build/python -DCMAKE_BUILD_TYPE=Release \
  -DKVDEPOT_BUILD_PYTHON=ON -DKVDEPOT_ENABLE_CUDA=OFF \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/python --parallel
export PYTHONPATH="$PWD/build/python:$PWD/integrations/vllm${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python -m pytest tests/python -q
.venv/bin/python integrations/vllm/validate.py \
  --model /absolute/path/to/Qwen2.5-0.5B-Instruct
```

Validation compares independent baseline, connector, and small-capacity eviction runs, checks exact output token IDs, and verifies restored KV bytes after poisoning destination blocks. Results and logs are in `build/vllm/integration/`. The adapter requires single-GPU eager execution, one active request, full attention, and disabled chunked prefill and asynchronous scheduling; vLLM's GPU prefix caching remains enabled and is the first cache tier. See the [setup, design, and validation guide](docs/vllm.md) for the full supported scope. The controlled benchmark does not show a latency benefit yet; see the [vLLM performance guide](docs/vllm-benchmark.md).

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

## End-to-end lifecycle demo

```bash
cmake --preset cuda-release
cmake --build --preset cuda-release --parallel
ctest --preset cuda-release
./build/cuda-release/kvdepot_cache_demo
```

The default workload saves 512 KiB and restores 256 KiB for a shared prefix of 64 tokens, leaving 67 tokens uncached. One complete warmup precedes three measured rounds. Results include hardware, CUDA versions, block shape, capacity, timings, checksums, and verification that the uncached suffix was not overwritten.

Use `--help` for workload options, `--reuse-blocks 8 --suffix-tokens 0` for a full hit, or `--reuse-blocks 0` for a total miss. Timings cover completed API operations, including host copies and bookkeeping; synthetic prefill does not represent model inference or inference speedup. See the [measurement guide](docs/lifecycle.md) for precise timing boundaries and reproducible commands.

## License

This project is licensed under the [MIT License](LICENSE).
