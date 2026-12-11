# kvdepot

`kvdepot` is an educational C++ project for storing and reusing LLM KV cache data. It starts with a small, testable implementation on a single machine, with CUDA transfers and inference framework adapters planned for later stages.

Inspired by LMCache, the project aims to organize KV data into reusable blocks, identify cached blocks by model context and token prefix, and transfer data between host and GPU memory. It is not a drop-in LMCache replacement.

## Development status

Stage 3: the CPU host store provides explicit ownership/error contracts, cumulative statistics, and allocation-failure safety behind a private implementation. Prefix planning finds the longest contiguous sequence of complete blocks available for every layer, using full preceding context and collision-safe key equality. Release microbenchmarks and sanitizer presets are available. CUDA transfers and inference framework adapters are not implemented yet.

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
find include src tests examples benchmarks -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
  | xargs -0 clang-format-18 --dry-run --Werror
```

## Documentation

See the [roadmap](docs/roadmap.md), [API contracts](docs/api.md), [prefix design](docs/prefix.md), [testing guide](docs/testing.md), and [CPU benchmarks](docs/benchmarks.md). Documents under `docs/` are written in Chinese; all other repository content uses English.
