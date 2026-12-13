#include "kvdepot/prefix.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

kvdepot::CacheConfig config() { return {"model-a", 2, 4, 64, 2, kvdepot::DataType::float16, 128}; }

const std::vector<std::int32_t> prompt{10, 20, 30, 40, 50, 60};

std::vector<kvdepot::BlockKey> keys_for(const std::vector<std::int32_t>& tokens) {
    auto keys = kvdepot::make_block_keys(config(), tokens);
    require(keys.has_value(), "Valid configuration must produce keys");
    return std::move(*keys);
}

void put(kvdepot::HostStore& store, const kvdepot::BlockKey& key, std::byte value = std::byte{1}) {
    require(store.put(key, {value}) == kvdepot::PutStatus::inserted, "Insert must succeed");
}

kvdepot::PrefixPlan plan_for(const kvdepot::HostStore& store,
                             const std::vector<std::int32_t>& tokens) {
    auto plan = kvdepot::plan_prefix(store, config(), tokens);
    require(plan.has_value(), "Valid configuration must produce a plan");
    require(plan->cached_tokens + plan->uncached_tokens == tokens.size(),
            "Plan must account for every input token");
    return std::move(*plan);
}

void test_block_boundaries() {
    const auto keys = keys_for({10, 20, 30, 40, 50});
    require(keys.size() == 4, "Two full blocks with two layers must produce four keys");
    for (std::size_t i = 0; i < keys.size(); ++i) {
        require(keys[i].is_valid(), "Generated keys must be valid");
        require(keys[i].token_start == (i / 2) * 2, "Blocks must start at fixed boundaries");
        require(keys[i].layer_index == i % 2, "Keys must use block-major, layer-major order");
    }
    require(keys[0].tokens == std::vector<std::int32_t>({10, 20}), "First block token mismatch");
    require(keys[0].prefix_tokens.empty(), "First block has no preceding tokens");
    require(keys[2].tokens == std::vector<std::int32_t>({30, 40}), "Second block token mismatch");
    require(keys[2].prefix_tokens == std::vector<std::int32_t>({10, 20}),
            "Second block must retain its full context");
    require(keys == keys_for({10, 20, 30, 40, 99}), "A partial tail must not affect full blocks");
    require(keys_for({}).empty(), "Empty input must produce no keys");
    require(keys_for({10}).empty(), "A short request must produce no full blocks");
}

void test_hits_and_partial_tail() {
    kvdepot::HostStore store(128);
    for (const auto& key : keys_for(prompt)) {
        put(store, key);
    }
    auto plan = plan_for(store, prompt);
    require(plan.cached_tokens == 6 && plan.uncached_tokens == 0, "Full hit must reuse all tokens");
    require(plan.cached_keys == keys_for(prompt), "Full hit must return all restore keys");
    plan = plan_for(store, {10, 20, 30, 40, 99});
    require(plan.cached_tokens == 4 && plan.uncached_tokens == 1, "Partial tail must be uncached");
    require(plan.cached_keys.size() == 4, "Partial tail must not have restore keys");
    plan = plan_for(store, {10, 20, 99, 40, 50, 60});
    require(plan.cached_tokens == 2 && plan.uncached_tokens == 4, "Only shared prefix is reusable");
    require(plan_for(store, {}).cached_keys.empty(), "Empty input must have no restore keys");
    require(plan_for(store, {10}).uncached_tokens == 1, "Short request must be fully uncached");

    // Even if manually stored, a partial block cannot count as a reusable full block.
    auto partial = keys_for({10, 20}).front();
    partial.tokens = {10};
    put(store, partial);
    require(plan_for(store, {10}).cached_tokens == 0, "Stored partial blocks must be ignored");
}

void test_gaps_and_missing_layers() {
    const auto keys = keys_for(prompt);
    kvdepot::HostStore empty(128);
    require(plan_for(empty, prompt).uncached_tokens == prompt.size(), "Empty store must miss");
    for (std::size_t missing = 0; missing < keys.size(); ++missing) {
        kvdepot::HostStore store(128);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (i != missing) {
                put(store, keys[i]);
            }
        }
        const auto plan = plan_for(store, prompt);
        const auto expected_tokens = (missing / 2) * 2;
        require(plan.cached_tokens == expected_tokens, "Must stop at the first incomplete block");
        require(plan.cached_keys.size() == expected_tokens,
                "Must discard all layer keys belonging to the incomplete block");
    }
}

std::uint64_t constant_hash(const kvdepot::BlockKey&) noexcept { return 0; }

void test_context_and_collisions() {
    kvdepot::HostStore store(128, kvdepot::BlockKeyHash{constant_hash});
    const auto first = keys_for({10, 20, 30, 40});
    const auto second = keys_for({90, 20, 30, 40});
    require(first[2].tokens == second[2].tokens, "Test needs identical current block tokens");
    require(first[2] != second[2], "Different preceding tokens must produce different keys");
    for (const auto& key : first) {
        put(store, key, std::byte{1});
    }
    put(store, second[0], std::byte{2});
    put(store, second[1], std::byte{2});
    require(plan_for(store, {90, 20, 30, 40}).cached_tokens == 2,
            "Matching current tokens must not reuse KV from a different context");
    require(!store.contains(second[2]), "Hash collision must not count as an exact match");
    put(store, second[2], std::byte{2});
    put(store, second[3], std::byte{2});
    require(plan_for(store, {90, 20, 30, 40}).cached_tokens == 4, "Both contexts can coexist");
    require(store.get(first[2]) == kvdepot::ByteBuffer{std::byte{1}},
            "First context data corrupted");
    require(store.get(second[2]) == kvdepot::ByteBuffer{std::byte{2}},
            "Second context data corrupted");
    require(store.erase(second[2]), "Erase must locate the exact colliding key");
    require(store.contains(first[2]), "Erasing a collision must preserve other keys");
}

void test_metadata_isolation() {
    kvdepot::HostStore store(128);
    for (const auto& key : keys_for(prompt)) {
        put(store, key);
    }
    std::vector<kvdepot::CacheConfig> variants(6, config());
    variants[0].model_id = "another-model-revision";
    variants[1].dtype = kvdepot::DataType::bfloat16;
    variants[2].num_kv_heads = 8;
    variants[3].head_dim = 128;
    variants[4].block_tokens = 3;
    variants[5].num_layers = 3;
    for (const auto& variant : variants) {
        const auto plan = kvdepot::plan_prefix(store, variant, prompt);
        require(plan.has_value() && plan->cached_tokens == 0,
                "Incompatible metadata or a missing layer must prevent prefix reuse");
    }
}

void test_invalid_configuration_and_key() {
    kvdepot::HostStore store(128);
    std::vector<kvdepot::CacheConfig> invalid(8, config());
    invalid[0].model_id.clear();
    invalid[1].num_layers = 0;
    invalid[2].num_kv_heads = 0;
    invalid[3].head_dim = 0;
    invalid[4].block_tokens = 0;
    invalid[5].max_bytes = 0;
    invalid[6].dtype = static_cast<kvdepot::DataType>(99);
    invalid[7].block_tokens = std::numeric_limits<std::size_t>::max();
    for (const auto& cfg : invalid) {
        if (cfg.block_tokens == std::numeric_limits<std::uint32_t>::max()) {
            continue;  // This value is representable on a 32-bit host.
        }
        require(!kvdepot::make_block_keys(cfg, prompt), "Invalid config must not generate keys");
        require(!kvdepot::plan_prefix(store, cfg, prompt),
                "Invalid config must not produce a plan");
        require(!kvdepot::plan_prefix(store, cfg, {}), "Empty input must still validate config");
    }
    auto key = keys_for(prompt)[2];
    key.prefix_tokens.clear();
    require(!key.is_valid(), "Offset must match prefix length");
    require(store.put(key, {std::byte{1}}) == kvdepot::PutStatus::rejected_invalid_key,
            "Noninitial blocks must not omit their preceding context");
}

void test_stable_hash() {
    const auto key = keys_for(prompt)[3];
    require(kvdepot::stable_block_hash(key) == UINT64_C(0x3a9b9e5db518fc2e),
            "Stable encoding/hash changed unexpectedly");
    const auto other_key = keys_for(prompt)[4];
    const kvdepot::BlockKeyHash fast_hash;
    require(fast_hash(key) == fast_hash(key), "Fast index hash must be deterministic");
    require(fast_hash(key) != fast_hash(other_key), "Distinct test keys should hash differently");
}

void test_planning_does_not_touch_lru() {
    const auto keys = keys_for(prompt);
    kvdepot::HostStore store(4);
    for (std::size_t i = 0; i < 4; ++i) {
        put(store, keys[i]);
    }
    const auto plan = plan_for(store, {10, 20});
    require(plan.cached_tokens == 2, "First block must be cached before eviction");
    require(store.bytes_used() == 4, "Planning must not change payload accounting");
    put(store, keys[4]);
    require(!store.contains(keys[0]), "Planning must preserve LRU order");
    require(!store.get(plan.cached_keys.front()),
            "Plan is a snapshot, not an eviction reservation");
}

}  // namespace

int main() {
    const std::pair<const char*, void (*)()> tests[] = {
        {"block boundaries", test_block_boundaries},
        {"hits and partial tail", test_hits_and_partial_tail},
        {"gaps and missing layers", test_gaps_and_missing_layers},
        {"context and collisions", test_context_and_collisions},
        {"metadata isolation", test_metadata_isolation},
        {"invalid configuration and key", test_invalid_configuration_and_key},
        {"stable hash", test_stable_hash},
        {"planning preserves LRU", test_planning_does_not_touch_lru},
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
