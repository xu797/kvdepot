#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "kvdepot/host_store.hpp"
#include "kvdepot/types.hpp"

namespace kvdepot {

struct PrefixPlan {
    std::size_t cached_tokens = 0;
    std::size_t uncached_tokens = 0;
    // Block-major, then layer-major; contains all layers for each cached block.
    std::vector<BlockKey> cached_keys;
};

// Build keys for complete blocks only, ordered by block and then layer.
// Empty input is valid. Invalid configuration returns nullopt.
[[nodiscard]] std::optional<std::vector<BlockKey>> make_block_keys(
    const CacheConfig& config, std::span<const std::int32_t> tokens);

// Build one layer-zero key per complete block for a shared all-layer payload.
[[nodiscard]] std::optional<std::vector<BlockKey>> make_block_group_keys(
    const CacheConfig& config, std::span<const std::int32_t> tokens);

// Stop at the first block missing any layer. A partial tail is always uncached.
// Planning does not copy payloads, refresh LRU, or reserve entries against eviction.
// It records contains() queries in store statistics, even if planning later throws.
// Invalid configuration returns nullopt. Memory allocation failures may throw.
[[nodiscard]] std::optional<PrefixPlan> plan_prefix(const HostStore& store,
                                                    const CacheConfig& config,
                                                    std::span<const std::int32_t> tokens);

}  // namespace kvdepot
