#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "kvdepot/host_store.hpp"
#include "kvdepot/prefix.hpp"

namespace {

// Test-only allocation fault injection. Production code has no allocator hook.
thread_local int allocations_before_failure = -1;

class FailAllocation {
   public:
    explicit FailAllocation(int count) { allocations_before_failure = count; }
    ~FailAllocation() { allocations_before_failure = -1; }
};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

kvdepot::BlockKey key(std::int32_t token) {
    return {"contract-model", kvdepot::DataType::float16, 1, 1, 1, 0, 0, {token}, {}};
}

void put(kvdepot::HostStore& store, std::int32_t token, std::size_t bytes) {
    require(store.put(key(token), kvdepot::ByteBuffer(bytes, std::byte{7})) ==
                kvdepot::PutStatus::inserted,
            "Insert failed");
}

void test_statistics_and_reset() {
    kvdepot::HostStore store(6);
    require(store.stats() == kvdepot::StoreStats{}, "New store counters must be zero");
    put(store, 1, 2);
    put(store, 2, 3);
    require(store.put(key(1), {std::byte{9}}) == kvdepot::PutStatus::replaced,
            "Replacement failed");
    const auto& view = store;
    require(view.contains(key(1)), "contains hit failed");
    require(!view.contains(key(3)), "contains miss failed");
    require(store.get(key(2))->size() == 3, "get hit failed");
    require(!store.get(key(3)), "get miss failed");
    require(store.put({}, {}) == kvdepot::PutStatus::rejected_invalid_key, "Key validation order");
    require(store.put(key(1), {}) == kvdepot::PutStatus::rejected_empty_payload, "Empty rejection");
    require(store.put(key(1), kvdepot::ByteBuffer(7)) == kvdepot::PutStatus::rejected_too_large,
            "Oversize rejection");
    // LRU is [2, 1]. Inserting 5 bytes requires evicting both existing entries.
    put(store, 3, 5);
    const kvdepot::StoreStats expected{4, 2, 2, 3, 1, 3, 11, 3, 2, 4};
    require(store.stats() == expected, "Counters must follow the documented accounting rules");
    require(store.bytes_used() == 5 && store.size() == 1, "Payload usage mismatch");
    require(store.erase(key(3)), "Erase failed");
    store.clear();
    require(store.stats() == expected, "Erase/clear must not count as eviction or reset stats");
    put(store, 4, 2);
    store.reset_stats();
    require(store.stats() == kvdepot::StoreStats{}, "Reset must zero counters");
    require(store.bytes_used() == 2 && store.size() == 1, "Reset must preserve entries");
}

void test_rejection_ownership_and_replacement() {
    kvdepot::HostStore disabled(0);
    require(disabled.put(key(1), {std::byte{1}}) == kvdepot::PutStatus::rejected_too_large,
            "Zero capacity must reject nonempty payloads");
    require(disabled.put(key(1), {}) == kvdepot::PutStatus::rejected_empty_payload,
            "Zero capacity must not accumulate empty payloads");
    kvdepot::HostStore store(6);
    auto original_key = key(1);
    kvdepot::ByteBuffer original{std::byte{1}, std::byte{2}};
    require(store.put(original_key, original) == kvdepot::PutStatus::inserted, "Insert failed");
    original_key.tokens[0] = 9;
    original[0] = std::byte{9};
    auto restored = store.get(key(1));
    require(restored == kvdepot::ByteBuffer({std::byte{1}, std::byte{2}}), "Input aliasing");
    restored->front() = std::byte{9};
    require(store.get(key(1))->front() == std::byte{1}, "Output aliasing");
    put(store, 2, 2);
    put(store, 3, 2);
    require(store.put(key(1), kvdepot::ByteBuffer(7)) == kvdepot::PutStatus::rejected_too_large,
            "Oversized replacement must be rejected");
    put(store, 4, 2);
    require(!store.contains(key(1)), "Rejected replacement must not refresh LRU");
    require(store.put(key(2), kvdepot::ByteBuffer(5, std::byte{8})) == kvdepot::PutStatus::replaced,
            "Growing replacement failed");
    require(store.size() == 1 && store.bytes_used() == 5, "Replacement must evict other entries");
    require(store.get(key(2)) == kvdepot::ByteBuffer(5, std::byte{8}),
            "Replaced payload corrupted");
}

void test_prefix_query_accounting() {
    const kvdepot::CacheConfig config{"contract-model", 2, 1, 1, 1, kvdepot::DataType::float16, 8};
    const std::vector<std::int32_t> tokens{1, 2};
    const auto keys = kvdepot::make_block_keys(config, tokens);
    kvdepot::HostStore store(8);
    for (std::size_t i = 0; i < 3; ++i) {
        require(store.put((*keys)[i], {std::byte{1}}) == kvdepot::PutStatus::inserted,
                "Insert failed");
    }
    store.reset_stats();
    const auto plan = kvdepot::plan_prefix(store, config, tokens);
    require(plan && plan->cached_tokens == 1, "Prefix must stop at missing layer");
    const auto stats = store.stats();
    require(stats.lookups == 4 && stats.hits == 3 && stats.misses == 1 && stats.bytes_read == 0,
            "Prefix counts block-layer probes, not reusable token counts");
}

void test_insert_allocation_failures() {
    for (const bool populated : {false, true}) {
        bool reached_success = false;
        int failures_seen = 0;
        for (int fail_after = 0; fail_after < 32; ++fail_after) {
            kvdepot::HostStore store(4);
            if (populated) {
                put(store, 1, 2);
                put(store, 2, 2);
            }
            auto incoming_key = key(3);
            kvdepot::ByteBuffer incoming(3, std::byte{8});
            const auto before = store.stats();
            bool failed = false;
            kvdepot::PutStatus status{};
            try {
                const FailAllocation failure(fail_after);
                status = store.put(std::move(incoming_key), std::move(incoming));
            } catch (const std::bad_alloc&) {
                failed = true;
            }
            if (!failed) {
                require(status == kvdepot::PutStatus::inserted && store.bytes_used() == 3,
                        "Insert must succeed when allocations are available");
                reached_success = true;
                break;
            }
            ++failures_seen;
            require(store.stats() == before, "Failed insert must preserve statistics");
            require(store.size() == (populated ? 2U : 0U), "Failed insert must preserve size");
            require(store.bytes_used() == (populated ? 4U : 0U),
                    "Failed insert must preserve bytes");
            require(!store.contains(key(3)), "Failed insert must not leave an indexed entry");
            if (populated) {
                put(store, 4, 2);
                require(!store.contains(key(1)) && store.contains(key(2)),
                        "Failed insert must preserve eviction order");
                require(store.get(key(2)) == kvdepot::ByteBuffer(2, std::byte{7}),
                        "Failed insert must preserve existing payloads");
            }
        }
        require(reached_success && failures_seen > 0,
                "Allocation sweep must test failure and success");
    }
}

void test_get_and_argument_allocation_failures() {
    kvdepot::HostStore store(4);
    put(store, 1, 2);
    put(store, 2, 2);
    const auto first_key = key(1);
    const auto before = store.stats();
    bool failed = false;
    try {
        const FailAllocation failure(0);
        (void)store.get(first_key);
    } catch (const std::bad_alloc&) {
        failed = true;
    }
    require(failed && store.stats() == before, "Failed get copy must not count as a read/hit");
    const kvdepot::ByteBuffer replacement(3);
    failed = false;
    try {
        const FailAllocation failure(0);
        (void)store.put(first_key, replacement);
    } catch (const std::bad_alloc&) {
        failed = true;
    }
    require(failed && store.stats() == before, "Argument copy failure must preserve store state");
    put(store, 3, 2);
    require(!store.contains(first_key), "Failed operations must not refresh LRU");
    require(store.get(key(2)) == kvdepot::ByteBuffer(2, std::byte{7}),
            "Failed copy corrupted data");
}

}  // namespace

void* operator new(std::size_t bytes) {
    if (allocations_before_failure == 0) {
        throw std::bad_alloc{};
    }
    if (allocations_before_failure > 0) {
        --allocations_before_failure;
    }
    if (void* memory = std::malloc(bytes == 0 ? 1 : bytes)) {
        return memory;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept { std::free(memory); }

static_assert(!std::is_copy_constructible_v<kvdepot::HostStore>);
static_assert(!std::is_move_constructible_v<kvdepot::HostStore>);

int main() {
    const std::pair<const char*, void (*)()> tests[] = {
        {"statistics and reset", test_statistics_and_reset},
        {"rejection, ownership and replacement", test_rejection_ownership_and_replacement},
        {"prefix query accounting", test_prefix_query_accounting},
        {"insert allocation failures", test_insert_allocation_failures},
        {"get and argument allocation failures", test_get_and_argument_allocation_failures},
    };
    int failures = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "PASS: " << name << '\n';
        } catch (const std::exception& error) {
            std::cerr << "FAIL: " << name << ": " << error.what() << '\n';
            ++failures;
        }
    }
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
