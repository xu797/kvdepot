#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "kvdepot/host_store.hpp"
#include "kvdepot/version.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::size_t blocks = 128;
    std::size_t payload_bytes = 16384;
    std::size_t iterations = 10000;
    std::size_t rounds = 3;
    std::uint32_t seed = 42;
};

struct Measurement {
    double seconds = 0;
    std::uint64_t operations = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::size_t parse_integer(std::string_view input) {
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
    if (error != std::errc{} || end != input.data() + input.size()) {
        throw std::invalid_argument("Expected a nonnegative decimal integer");
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) {
            throw std::invalid_argument("Each option requires a value; use --help for usage");
        }
        const std::string_view name = argv[i];
        const auto value = parse_integer(argv[i + 1]);
        if (name == "--blocks") {
            options.blocks = value;
        } else if (name == "--payload-bytes") {
            options.payload_bytes = value;
        } else if (name == "--iterations") {
            options.iterations = value;
        } else if (name == "--rounds") {
            options.rounds = value;
        } else if (name == "--seed" && value <= std::numeric_limits<std::uint32_t>::max()) {
            options.seed = static_cast<std::uint32_t>(value);
        } else {
            throw std::invalid_argument("Unknown option or out-of-range seed");
        }
    }
    require(options.blocks > 0 && options.payload_bytes > 0 && options.iterations > 0 &&
                options.rounds > 0,
            "blocks, payload-bytes, iterations and rounds must be positive");
    require(options.blocks <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
            "blocks exceeds the token ID range");
    require(options.blocks <= std::numeric_limits<std::size_t>::max() / options.payload_bytes,
            "Capacity calculation overflow");
    const auto max_count = std::numeric_limits<std::uint64_t>::max();
    require(options.blocks <= max_count / options.rounds / options.payload_bytes &&
                options.iterations <= max_count / options.rounds / options.payload_bytes,
            "Measurement counter overflow");
    return options;
}

std::string cpu_name() {
    std::ifstream input("/proc/cpuinfo");
    std::string line;
    while (std::getline(input, line)) {
        if (line.starts_with("model name")) {
            const auto colon = line.find(':');
            if (colon != std::string::npos) {
                return line.substr(colon + 1);
            }
        }
    }
    return "unavailable";
}

void record(Measurement& result, Clock::time_point start, std::size_t operations,
            const kvdepot::StoreStats& stats) {
    result.seconds += std::chrono::duration<double>(Clock::now() - start).count();
    result.operations += operations;
    result.payload_bytes += stats.bytes_written + stats.bytes_read;
    result.hits += stats.hits;
    result.misses += stats.misses;
}

void print_measurement(std::string_view name, const Measurement& result) {
    require(result.seconds > 0, "Timer resolution too low; increase the workload");
    std::cout << "phase=" << name << " operations=" << result.operations
              << " seconds=" << result.seconds
              << " ns_per_op=" << result.seconds * 1e9 / static_cast<double>(result.operations)
              << " payload_MiB_per_s="
              << static_cast<double>(result.payload_bytes) / (1024.0 * 1024.0) / result.seconds
              << " hits=" << result.hits << " misses=" << result.misses << '\n';
}

void run(const Options& options) {
    const auto capacity = options.blocks * options.payload_bytes;
    std::vector<kvdepot::BlockKey> keys;
    std::vector<kvdepot::BlockKey> misses;
    for (std::size_t i = 0; i < options.blocks; ++i) {
        // Independent first blocks avoid measuring quadratic prefix construction.
        std::vector<std::int32_t> tokens(16, 1);
        tokens[0] = static_cast<std::int32_t>(i);
        keys.push_back({"bench-model", kvdepot::DataType::float16, 4, 64, 16, 0, 0, tokens, {}});
        misses.push_back(keys.back());
        misses.back().model_id = "missing-model";
    }
    std::mt19937 random(options.seed);
    kvdepot::ByteBuffer payload(options.payload_bytes);
    for (auto& value : payload) {
        value = static_cast<std::byte>(random() & 0xffU);
    }
    std::vector<std::size_t> order(options.iterations);
    for (auto& index : order) {
        index = static_cast<std::size_t>(random()) % options.blocks;
    }

    std::cout << "benchmark=host_store version=" << kvdepot::version()
              << " compiler=" << KVDEPOT_BENCH_COMPILER << " build=" << KVDEPOT_BENCH_BUILD_TYPE
              << " pointer_bits=" << sizeof(void*) * 8 << '\n'
              << "cpu=" << cpu_name() << " hardware_threads=" << std::thread::hardware_concurrency()
              << '\n'
              << "blocks=" << options.blocks << " payload_bytes=" << options.payload_bytes
              << " capacity_bytes=" << capacity << " iterations=" << options.iterations
              << " rounds=" << options.rounds << " seed=" << options.seed << '\n'
              << "key_tokens=16 prefix_tokens=0 layer=0 dtype=float16 kv_heads=4 head_dim=64\n"
              << "workload=sequential_insert,random_hit,random_miss,random_read threads=1\n"
              << "warmup=one_untimed_contains_and_get_per_key_per_round metrics=enabled\n"
              << "timing=steady_clock insert=copy_key_and_payload read=allocate_and_copy\n";

    std::array<Measurement, 4> results{};
    std::uint64_t checksum = 0;
    for (std::size_t round = 0; round < options.rounds; ++round) {
        // Each insertion trial starts with a new store. Setup and destruction
        // are outside timing; node allocations and argument copies are inside.
        kvdepot::HostStore store(capacity);
        auto start = Clock::now();
        for (const auto& key : keys) {
            require(store.put(key, payload) == kvdepot::PutStatus::inserted, "Insert failed");
        }
        record(results[0], start, keys.size(), store.stats());
        require(store.size() == options.blocks && store.bytes_used() == capacity,
                "Unexpected resident payload size");
        for (const auto& key : keys) {
            require(store.contains(key), "Warmup lookup failed");
            require(store.get(key) == payload, "Full payload validation failed");
        }

        store.reset_stats();
        start = Clock::now();
        for (const auto index : order) {
            require(store.contains(keys[index]), "Expected a cache hit");
        }
        record(results[1], start, order.size(), store.stats());

        store.reset_stats();
        start = Clock::now();
        for (const auto index : order) {
            require(!store.contains(misses[index]), "Expected a cache miss");
        }
        record(results[2], start, order.size(), store.stats());

        store.reset_stats();
        start = Clock::now();
        for (const auto index : order) {
            const auto restored = store.get(keys[index]);
            require(restored && restored->size() == payload.size(), "Read failed");
            checksum += std::to_integer<unsigned int>(restored->front());
            checksum += std::to_integer<unsigned int>(restored->back());
        }
        record(results[3], start, order.size(), store.stats());
        require(store.stats().evictions == 0, "Working set must fit without eviction");
    }
    std::cout << std::fixed << std::setprecision(6);
    const std::array<std::string_view, 4> phases{"insert", "contains_hit", "contains_miss",
                                                 "get_copy"};
    for (std::size_t i = 0; i < phases.size(); ++i) {
        print_measurement(phases[i], results[i]);
    }
    std::cout << "checksum=" << checksum << " validation=passed\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "Usage: kvdepot_host_bench [--blocks 128] [--payload-bytes 16384] "
                     "[--iterations 10000] [--rounds 3] [--seed 42]\n";
        return EXIT_SUCCESS;
    }
    try {
        run(parse_options(argc, argv));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
