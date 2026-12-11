#include "kvdepot/prefix.hpp"

#include <iostream>
#include <vector>

int main() {
    const kvdepot::CacheConfig config{"demo-model", 2, 4, 64, 2, kvdepot::DataType::float16, 1024};
    kvdepot::HostStore store(config.max_bytes);
    const std::vector<std::int32_t> original{10, 20, 30, 40};
    const auto keys = kvdepot::make_block_keys(config, original);
    if (!keys) {
        std::cerr << "Invalid cache configuration\n";
        return 1;
    }
    for (const auto& key : *keys) {
        // Synthetic bytes demonstrate lookup; no model inference is performed.
        if (store.put(key, {std::byte{1}, std::byte{2}}) != kvdepot::PutStatus::inserted) {
            std::cerr << "Failed to store a block\n";
            return 1;
        }
    }

    const std::vector<std::vector<std::int32_t>> requests{
        original, {10, 20, 30, 40, 50}, {10, 20, 99, 40}, {90, 20, 30, 40}};
    for (const auto& request : requests) {
        const auto plan = kvdepot::plan_prefix(store, config, request);
        if (!plan) {
            std::cerr << "Failed to plan prefix reuse\n";
            return 1;
        }
        std::cout << "Request [";
        for (const auto token : request) {
            std::cout << token << ' ';
        }
        std::cout << "]: cached=" << plan->cached_tokens << ", uncached=" << plan->uncached_tokens
                  << ", restore_keys=" << plan->cached_keys.size() << '\n';
    }
    return 0;
}
