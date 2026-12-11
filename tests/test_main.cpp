#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "kvdepot/host_store.hpp"
#include "kvdepot/types.hpp"
#include "kvdepot/version.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                                    \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            std::cerr << __FILE__ << ':' << __LINE__ << ": check failed: " #condition "\n"; \
            ++failures;                                                                     \
        }                                                                                   \
    } while (false)

kvdepot::BlockKey key(std::string model, std::uint32_t layer, std::uint64_t start,
                      std::vector<std::int32_t> tokens) {
    return {std::move(model),
            kvdepot::DataType::float16,
            4,
            64,
            16,
            layer,
            start,
            std::move(tokens),
            std::vector<std::int32_t>(static_cast<std::size_t>(start), 0)};
}

kvdepot::ByteBuffer bytes(std::initializer_list<unsigned int> values) {
    kvdepot::ByteBuffer result;
    result.reserve(values.size());
    for (const auto value : values) {
        result.push_back(static_cast<std::byte>(value));
    }
    return result;
}

void test_config_and_key_validation() {
    kvdepot::CacheConfig config{"model-a", 2, 4, 64, 16, kvdepot::DataType::float16, 4096};
    CHECK(config.is_valid());
    config.block_tokens = 0;
    CHECK(!config.is_valid());

    const auto first = key("model-a", 0, 0, {10, 11});
    const auto same = key("model-a", 0, 0, {10, 11});
    const auto other_model = key("model-b", 0, 0, {10, 11});
    const auto other_layer = key("model-a", 1, 0, {10, 11});
    const auto other_tokens = key("model-a", 0, 0, {10, 12});
    auto other_layout = same;
    other_layout.dtype = kvdepot::DataType::float32;
    CHECK(first.is_valid());
    CHECK(first == same);
    CHECK(!(first == other_model));
    CHECK(!(first == other_layer));
    CHECK(!(first == other_tokens));
    CHECK(!(first == other_layout));
    CHECK(kvdepot::BlockKeyHash{}(first) == kvdepot::BlockKeyHash{}(same));
    CHECK(!key("model-a", 0, 0, {}).is_valid());
}

void test_insert_lookup_and_owned_copy() {
    kvdepot::HostStore store(16);
    const auto block_key = key("model-a", 0, 0, {1, 2});
    auto payload = bytes({1, 2, 3, 4});

    CHECK(store.put(block_key, payload) == kvdepot::PutStatus::inserted);
    payload[0] = std::byte{99};
    CHECK(store.contains(block_key));
    CHECK(store.get(block_key) == bytes({1, 2, 3, 4}));
    auto incompatible_layout = block_key;
    incompatible_layout.dtype = kvdepot::DataType::bfloat16;
    CHECK(!store.contains(incompatible_layout));
    CHECK(!store.get(incompatible_layout).has_value());
    CHECK(!store.get(key("model-a", 0, 4, {3, 4})).has_value());
    CHECK(store.size() == 1);
    CHECK(store.bytes_used() == 4);
}

void test_replacement_updates_accounting() {
    kvdepot::HostStore store(8);
    const auto first = key("model-a", 0, 0, {1});
    const auto second = key("model-a", 0, 1, {2});
    CHECK(store.put(first, bytes({1, 2, 3, 4})) == kvdepot::PutStatus::inserted);
    CHECK(store.put(second, bytes({5, 6})) == kvdepot::PutStatus::inserted);
    CHECK(store.put(first, bytes({7, 8, 9})) == kvdepot::PutStatus::replaced);
    CHECK(store.size() == 2);
    CHECK(store.bytes_used() == 5);
    CHECK(store.get(first) == bytes({7, 8, 9}));
}

void test_lru_eviction() {
    kvdepot::HostStore store(8);
    const auto first = key("model-a", 0, 0, {1});
    const auto second = key("model-a", 0, 1, {2});
    const auto third = key("model-a", 0, 2, {3});
    CHECK(store.put(first, bytes({1, 1, 1, 1})) == kvdepot::PutStatus::inserted);
    CHECK(store.put(second, bytes({2, 2, 2, 2})) == kvdepot::PutStatus::inserted);
    CHECK(
        store.get(first)
            .has_value());  // first becomes most recently used; second becomes least recently used.
    CHECK(store.put(third, bytes({3, 3, 3, 3})) == kvdepot::PutStatus::inserted);
    CHECK(store.contains(first));
    CHECK(!store.contains(second));
    CHECK(store.contains(third));
    CHECK(store.bytes_used() == 8);
}

void test_reject_invalid_and_oversized_blocks() {
    kvdepot::HostStore store(4);
    CHECK(store.put(key("model-a", 0, 0, {}), bytes({1})) ==
          kvdepot::PutStatus::rejected_invalid_key);
    CHECK(store.put(key("model-a", 0, 0, {1}), bytes({1, 2, 3, 4, 5})) ==
          kvdepot::PutStatus::rejected_too_large);
    CHECK(store.size() == 0);
    CHECK(store.bytes_used() == 0);
}

void test_erase_and_clear() {
    kvdepot::HostStore store(8);
    const auto first = key("model-a", 0, 0, {1});
    const auto second = key("model-a", 0, 1, {2});
    CHECK(store.put(first, bytes({1, 2, 3})) == kvdepot::PutStatus::inserted);
    CHECK(store.put(second, bytes({4, 5})) == kvdepot::PutStatus::inserted);
    CHECK(store.erase(first));
    CHECK(!store.erase(first));
    CHECK(store.bytes_used() == 2);
    store.clear();
    CHECK(store.size() == 0);
    CHECK(store.bytes_used() == 0);
}

}  // namespace

int main() {
    CHECK(kvdepot::version() == "0.1.0");
    test_config_and_key_validation();
    test_insert_lookup_and_owned_copy();
    test_replacement_updates_accounting();
    test_lru_eviction();
    test_reject_invalid_and_oversized_blocks();
    test_erase_and_clear();

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }

    std::cout << "All tests passed\n";
    return EXIT_SUCCESS;
}
