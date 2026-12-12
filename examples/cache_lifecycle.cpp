#include <cuda_runtime_api.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kvdepot/cuda_transfer.hpp"
#include "kvdepot/prefix.hpp"
#include "kvdepot/version.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::size_t blocks = 8;
    std::size_t reuse_blocks = 4;
    std::size_t block_tokens = 16;
    std::size_t suffix_tokens = 3;
    std::size_t layers = 4;
    std::size_t heads = 4;
    std::size_t head_dim = 64;
    std::size_t rounds = 3;
};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw kvdepot::CudaError(result, operation);
    }
}

std::size_t multiply(std::size_t left, std::size_t right) {
    require(right == 0 || left <= std::numeric_limits<std::size_t>::max() / right,
            "Size calculation overflow");
    return left * right;
}

std::size_t add(std::size_t left, std::size_t right) {
    require(left <= std::numeric_limits<std::size_t>::max() - right, "Size calculation overflow");
    return left + right;
}

std::size_t integer(std::string_view input) {
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
    require(error == std::errc{} && end == input.data() + input.size(),
            "Expected a nonnegative decimal integer");
    return value;
}

Options parse_options(int argc, char** argv) {
    Options result;
    for (int i = 1; i < argc; i += 2) {
        require(i + 1 < argc, "Each option requires a value; use --help for usage");
        const std::string_view name = argv[i];
        const auto value = integer(argv[i + 1]);
        if (name == "--blocks")
            result.blocks = value;
        else if (name == "--reuse-blocks")
            result.reuse_blocks = value;
        else if (name == "--block-tokens")
            result.block_tokens = value;
        else if (name == "--suffix-tokens")
            result.suffix_tokens = value;
        else if (name == "--layers")
            result.layers = value;
        else if (name == "--kv-heads")
            result.heads = value;
        else if (name == "--head-dim")
            result.head_dim = value;
        else if (name == "--rounds")
            result.rounds = value;
        else
            throw std::invalid_argument("Unknown option");
    }
    require(result.blocks > 0 && result.block_tokens > 0 && result.layers > 0 && result.heads > 0 &&
                result.head_dim > 0 && result.rounds > 0,
            "Block count, shape dimensions and rounds must be positive");
    require(result.reuse_blocks <= result.blocks, "reuse-blocks must not exceed blocks");
    require(result.suffix_tokens < result.block_tokens,
            "suffix-tokens must be smaller than a block");
    return result;
}

struct Workload {
    explicit Workload(const Options& options) {
        const auto prompt_size = multiply(options.blocks, options.block_tokens);
        const auto request_size = add(prompt_size, options.suffix_tokens);
        require(request_size < static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
                "Request exceeds the synthetic token ID range");
        // Per-layer layout: [K/V=2][tokens][KV heads][head dimension], FP16 bytes.
        const auto bytes_per_token = multiply(4, multiply(options.heads, options.head_dim));
        block_bytes = multiply(options.block_tokens, bytes_per_token);
        resident_bytes = multiply(multiply(options.blocks, options.layers), block_bytes);
        destination_bytes = multiply(multiply(request_size, options.layers), bytes_per_token);
        expected_tokens = multiply(options.reuse_blocks, options.block_tokens);
        config = {"synthetic-model/fp16-layout-v1",
                  options.layers,
                  options.heads,
                  options.head_dim,
                  options.block_tokens,
                  kvdepot::DataType::float16,
                  resident_bytes};
        require(config.is_valid(), "Configuration fields exceed supported ranges");
        prompt.resize(prompt_size);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>(i + 1);
        }
        request = prompt;
        if (expected_tokens < prompt.size()) {
            request[expected_tokens] = -1;  // A different context after the shared prefix.
        }
        for (std::size_t i = prompt_size; i < request_size; ++i) {
            request.push_back(static_cast<std::int32_t>(i + 1));
        }
        auto generated = kvdepot::make_block_keys(config, prompt);
        require(generated.has_value(), "Key generation failed");
        keys = std::move(*generated);
    }

    kvdepot::CacheConfig config;
    std::vector<std::int32_t> prompt;
    std::vector<std::int32_t> request;
    std::vector<kvdepot::BlockKey> keys;
    std::size_t block_bytes = 0;
    std::size_t resident_bytes = 0;
    std::size_t destination_bytes = 0;
    std::size_t expected_tokens = 0;
};

struct DeviceDeleter {
    void operator()(std::byte* data) const noexcept { (void)cudaFree(data); }
};
using DeviceBuffer = std::unique_ptr<std::byte, DeviceDeleter>;

DeviceBuffer allocate(std::size_t bytes) {
    void* data = nullptr;
    check(cudaMalloc(&data, bytes), "cudaMalloc");
    return DeviceBuffer(static_cast<std::byte*>(data));
}

void release(DeviceBuffer& buffer) {
    // Keep ownership if cudaFree reports an error, allowing RAII cleanup to retry.
    check(cudaFree(buffer.get()), "Release old device KV");
    (void)buffer.release();
}

kvdepot::ByteBuffer synthetic_kv(const kvdepot::BlockKey& key, std::size_t bytes) {
    kvdepot::ByteBuffer result(bytes);
    auto state = kvdepot::stable_block_hash(key);
    // Deterministic raw bytes depend on the complete key; they are not model FP16 values.
    for (auto& byte : result) {
        state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        byte = static_cast<std::byte>(state >> 56U);
    }
    return result;
}

std::uint64_t checksum(const kvdepot::ByteBuffer& bytes) {
    std::uint64_t result = UINT64_C(14695981039346656037);
    for (auto byte : bytes) {
        result ^= std::to_integer<std::uint8_t>(byte);
        result *= UINT64_C(1099511628211);
    }
    return result;
}

struct Timings {
    double cold_plan_ms = 0;
    double simulated_prefill_ms = 0;
    double save_ms = 0;
    double release_ms = 0;
    double host_plan_ms = 0;
    double allocate_ms = 0;
    double restore_ms = 0;
    std::size_t restored_bytes = 0;
    std::size_t restore_keys = 0;
    std::uint64_t checksum = 0;
};

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Timings run_round(const Workload& workload) {
    Timings result;
    kvdepot::HostStore store(workload.resident_bytes);
    // Transfer is destroyed before device buffers if an operation throws.
    auto original_device = allocate(workload.resident_bytes);
    DeviceBuffer restored_device;
    kvdepot::CudaTransfer transfer(workload.block_bytes);

    auto start = Clock::now();
    const auto cold = kvdepot::plan_prefix(store, workload.config, workload.request);
    result.cold_plan_ms = elapsed_ms(start);
    require(cold && cold->cached_tokens == 0 && cold->uncached_tokens == workload.request.size(),
            "Empty host store must produce a cold miss");

    start = Clock::now();
    for (std::size_t i = 0; i < workload.keys.size(); ++i) {
        const auto payload = synthetic_kv(workload.keys[i], workload.block_bytes);
        check(cudaMemcpy(original_device.get() + i * workload.block_bytes, payload.data(),
                         payload.size(), cudaMemcpyHostToDevice),
              "Upload simulated KV");
        // Pageable host memory must not be released before its copy completes.
        check(cudaStreamSynchronize(nullptr), "Wait for simulated prefill upload");
    }
    result.simulated_prefill_ms = elapsed_ms(start);

    store.reset_stats();
    start = Clock::now();
    for (std::size_t i = 0; i < workload.keys.size(); ++i) {
        require(
            transfer.begin_save(workload.keys[i], original_device.get() + i * workload.block_bytes,
                                workload.block_bytes) == kvdepot::TransferStatus::started,
            "D2H save did not start");
        require(transfer.finish_save(store) == kvdepot::PutStatus::inserted, "Host save failed");
    }
    result.save_ms = elapsed_ms(start);
    const auto saved_stats = store.stats();
    require(store.bytes_used() == workload.resident_bytes && store.size() == workload.keys.size() &&
                saved_stats.bytes_written == workload.resident_bytes && saved_stats.evictions == 0,
            "All simulated KV must remain resident in the host store");

    start = Clock::now();
    release(original_device);
    result.release_ms = elapsed_ms(start);
    require(!original_device, "Old GPU KV must be released before prefix reuse");

    store.reset_stats();
    start = Clock::now();
    const auto plan = kvdepot::plan_prefix(store, workload.config, workload.request);
    result.host_plan_ms = elapsed_ms(start);
    require(plan && plan->cached_tokens == workload.expected_tokens &&
                plan->uncached_tokens == workload.request.size() - workload.expected_tokens,
            "Unexpected reusable prefix or uncached suffix");
    result.restore_keys = plan->cached_keys.size();
    result.restored_bytes = multiply(result.restore_keys, workload.block_bytes);

    start = Clock::now();
    restored_device = allocate(workload.destination_bytes);
    check(cudaMemset(restored_device.get(), 0xa5, workload.destination_bytes),
          "Initialize destination");
    check(cudaStreamSynchronize(nullptr), "Wait for destination initialization");
    result.allocate_ms = elapsed_ms(start);

    store.reset_stats();
    start = Clock::now();
    for (std::size_t i = 0; i < plan->cached_keys.size(); ++i) {
        require(transfer.begin_restore(store, plan->cached_keys[i],
                                       restored_device.get() + i * workload.block_bytes,
                                       workload.block_bytes) == kvdepot::TransferStatus::started,
                "H2D restore did not start");
        transfer.finish_restore();
    }
    result.restore_ms = elapsed_ms(start);
    require(store.stats().bytes_read == result.restored_bytes &&
                store.stats().hits == result.restore_keys && store.stats().misses == 0,
            "Restore accounting mismatch");

    // Validation copies and expected data generation are outside all measured phases.
    kvdepot::ByteBuffer actual(workload.destination_bytes);
    check(cudaMemcpy(actual.data(), restored_device.get(), actual.size(), cudaMemcpyDeviceToHost),
          "Read back restored GPU allocation");
    kvdepot::ByteBuffer expected(workload.destination_bytes, std::byte{0xa5});
    for (std::size_t i = 0; i < plan->cached_keys.size(); ++i) {
        require(plan->cached_keys[i] == workload.keys[i], "Restore key order mismatch");
        const auto payload = synthetic_kv(plan->cached_keys[i], workload.block_bytes);
        std::copy(payload.begin(), payload.end(), expected.data() + i * workload.block_bytes);
    }
    require(actual == expected, "Restored bytes differ or uncached suffix was overwritten");
    result.checksum = checksum(actual);
    require(result.checksum == checksum(expected), "Checksum mismatch");
    return result;
}

std::string cpu_name() {
    std::ifstream input("/proc/cpuinfo");
    std::string line;
    while (std::getline(input, line)) {
        if (line.starts_with("model name") && line.find(':') != std::string::npos) {
            return line.substr(line.find(':') + 1);
        }
    }
    return "unavailable";
}

void print_phase(std::size_t round, std::string_view phase, double ms, std::size_t bytes = 0) {
    std::cout << "round=" << round << " phase=" << phase << " wall_ms=" << ms << " bytes=" << bytes;
    if (bytes > 0 && ms > 0) {
        std::cout << " effective_MiB_per_s="
                  << static_cast<double>(bytes) / (1024.0 * 1024.0) / (ms / 1000.0);
    }
    std::cout << '\n';
}

void run(const Options& options, const Workload& workload) {
    check(cudaSetDevice(0), "cudaSetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
    int runtime = 0;
    int driver = 0;
    check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    std::cout << "demo=cache_lifecycle version=" << kvdepot::version()
              << " compiler=" << KVDEPOT_DEMO_COMPILER << " build=" << KVDEPOT_DEMO_BUILD_TYPE
              << '\n'
              << "gpu=" << properties.name << " gpu_memory_bytes=" << properties.totalGlobalMem
              << " cuda_runtime=" << runtime << " cuda_driver=" << driver << '\n'
              << "cpu=" << cpu_name() << '\n'
              << "blocks=" << options.blocks << " reuse_blocks=" << options.reuse_blocks
              << " block_tokens=" << options.block_tokens
              << " suffix_tokens=" << options.suffix_tokens << " layers=" << options.layers
              << " kv_heads=" << options.heads << " head_dim=" << options.head_dim
              << " dtype=float16 rounds=" << options.rounds << '\n'
              << "block_layer_bytes=" << workload.block_bytes
              << " host_capacity_bytes=" << workload.resident_bytes
              << " source_gpu_bytes=" << workload.resident_bytes
              << " destination_gpu_bytes=" << workload.destination_bytes
              << " pinned_capacity_bytes=" << workload.block_bytes << '\n'
              << "timing=steady_clock_completed_api_wall_time transfers=serialized_single_slot\n"
              << "warmup=one_full_unreported_round synthetic_prefill=cpu_bytes_plus_upload\n"
              << "source_free=before_destination_allocation validation=outside_timed_phases\n";
    const auto warmup = run_round(workload);
    std::cout << "warmup_validation=passed\n" << std::fixed << std::setprecision(6);
    for (std::size_t round = 0; round < options.rounds; ++round) {
        const auto result = run_round(workload);
        require(result.checksum == warmup.checksum, "Repeated workload checksum changed");
        print_phase(round, "cold_miss_plan", result.cold_plan_ms);
        print_phase(round, "simulated_prefill", result.simulated_prefill_ms);
        print_phase(round, "save_d2h_and_host_put", result.save_ms, workload.resident_bytes);
        print_phase(round, "release_gpu_kv", result.release_ms);
        print_phase(round, "host_prefix_plan", result.host_plan_ms);
        print_phase(round, "allocate_and_initialize_destination", result.allocate_ms);
        print_phase(round, "restore_host_get_and_h2d", result.restore_ms, result.restored_bytes);
        std::cout << "round=" << round << " cached_tokens=" << workload.expected_tokens
                  << " uncached_tokens=" << workload.request.size() - workload.expected_tokens
                  << " restore_keys=" << result.restore_keys << " checksum=" << result.checksum
                  << " suffix_untouched=true validation=passed\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout
            << "Usage: kvdepot_cache_demo [--blocks 8] [--reuse-blocks 4] [--block-tokens 16] "
               "[--suffix-tokens 3] [--layers 4] [--kv-heads 4] [--head-dim 64] [--rounds 3]\n";
        return EXIT_SUCCESS;
    }
    try {
        const auto options = parse_options(argc, argv);
        const Workload workload(options);
        run(options, workload);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Cache lifecycle demo failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
