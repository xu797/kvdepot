# kvdepot

`kvdepot` is an educational C++ project for storing and reusing LLM KV cache data. It starts with a small, testable implementation on a single machine, with CUDA transfers and inference framework adapters planned for later stages.

Inspired by LMCache, the project aims to organize KV data into reusable blocks, identify cached blocks by model context and token prefix, and transfer data between host and GPU memory. It is not a drop-in LMCache replacement.

## Development status

Stage 1: the CPU host store supports owned payloads, exact block key lookup, a payload capacity limit, and LRU eviction. Prefix matching, CUDA transfers, and inference framework adapters are not implemented yet.

## Build and test

On Linux, use CMake 3.25 or newer, Make, and a compiler with C++20 support. The CPU build requires neither CUDA nor a third-party test framework. Run these commands from the repository root:

```bash
cmake --preset dev
cmake --build --preset dev --parallel
ctest --preset dev
```

CTest runs one executable containing checks for configuration and key validation, owned payload copies, cache hits and misses, incompatible layouts, replacement accounting, LRU eviction, invalid keys, oversized payloads, erase, and clear. For detailed output, run `ctest --preset dev --verbose` or `./build/dev/kvdepot_tests` directly.

Run the host store example:

```bash
./build/dev/kvdepot_demo
```

The example stores a small block in memory, retrieves it, and prints its size.

Formatting checks require `clang-format`:

```bash
find include src tests examples -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format --dry-run --Werror
```

## Documentation

See the [roadmap](docs/roadmap.md) and [testing guide](docs/testing.md) for milestones and local testing instructions. Documents under `docs/` are written in Chinese; all other repository content uses English.
