# kvdepot

`kvdepot` is an educational C++ project for storing and reusing LLM KV cache data. It starts with a small, testable implementation on a single machine, with CUDA transfers and inference framework adapters planned for later stages.

Inspired by LMCache, the project aims to organize KV data into reusable blocks, identify cached blocks by model context and token prefix, and transfer data between host and GPU memory. It is not a drop-in LMCache replacement.

## Development status

Stage 2: the CPU host store supports owned payloads, exact block key lookup, a payload capacity limit, and LRU eviction. Prefix planning finds the longest contiguous sequence of complete blocks available for every layer. Keys include preceding tokens, and a stable hash plus exact equality prevents incorrect reuse even when hashes collide. CUDA transfers and inference framework adapters are not implemented yet.

## Build and test

On Linux, use CMake 3.25 or newer, Make, and a compiler with C++20 support. The CPU build requires neither CUDA nor a third-party test framework. Run these commands from the repository root:

```bash
cmake --preset dev
cmake --build --preset dev --parallel
ctest --preset dev
```

CTest runs two executables: `kvdepot_tests` covers the host store, and `kvdepot_prefix_tests` covers block boundaries, prefix reuse, missing layers, context isolation, forced hash collisions, and stable hashing. For detailed output, run `ctest --preset dev --verbose`.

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

Formatting checks require `clang-format`:

```bash
find include src tests examples -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format --dry-run --Werror
```

## Documentation

See the [roadmap](docs/roadmap.md), [prefix design](docs/prefix.md), and [testing guide](docs/testing.md). Documents under `docs/` are written in Chinese; all other repository content uses English.
