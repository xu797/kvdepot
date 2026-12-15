#include "kvdepot/prefix.hpp"

#include <utility>

namespace kvdepot {
namespace {

BlockKey make_key(const CacheConfig& config, std::span<const std::int32_t> tokens,
                  std::size_t start, std::size_t layer) {
    const auto block = tokens.subspan(start, config.block_tokens);
    const auto prefix = tokens.first(start);
    return {config.model_id,
            config.dtype,
            static_cast<std::uint32_t>(config.num_kv_heads),
            static_cast<std::uint32_t>(config.head_dim),
            static_cast<std::uint32_t>(config.block_tokens),
            static_cast<std::uint32_t>(layer),
            start,
            {block.begin(), block.end()},
            {prefix.begin(), prefix.end()}};
}

}  // namespace

std::optional<std::vector<BlockKey>> make_block_keys(const CacheConfig& config,
                                                     std::span<const std::int32_t> tokens) {
    if (!config.is_valid()) {
        return std::nullopt;
    }

    std::vector<BlockKey> keys;
    for (std::size_t start = 0; tokens.size() - start >= config.block_tokens;
         start += config.block_tokens) {
        for (std::size_t layer = 0; layer < config.num_layers; ++layer) {
            keys.push_back(make_key(config, tokens, start, layer));
        }
    }
    return keys;
}

std::optional<std::vector<BlockKey>> make_block_group_keys(const CacheConfig& config,
                                                           std::span<const std::int32_t> tokens) {
    if (!config.is_valid()) {
        return std::nullopt;
    }
    std::vector<BlockKey> keys;
    for (std::size_t start = 0; tokens.size() - start >= config.block_tokens;
         start += config.block_tokens) {
        keys.push_back(make_key(config, tokens, start, 0));
    }
    return keys;
}

std::optional<PrefixPlan> plan_prefix(const HostStore& store, const CacheConfig& config,
                                      std::span<const std::int32_t> tokens) {
    if (!config.is_valid()) {
        return std::nullopt;
    }

    PrefixPlan plan;
    plan.uncached_tokens = tokens.size();
    for (std::size_t start = 0; tokens.size() - start >= config.block_tokens;
         start += config.block_tokens) {
        const auto previous_size = plan.cached_keys.size();
        for (std::size_t layer = 0; layer < config.num_layers; ++layer) {
            auto key = make_key(config, tokens, start, layer);
            if (!store.contains(key)) {
                // Discard keys for an incomplete set of layers in this block.
                plan.cached_keys.resize(previous_size);
                return plan;
            }
            plan.cached_keys.push_back(std::move(key));
        }
        plan.cached_tokens += config.block_tokens;
        plan.uncached_tokens -= config.block_tokens;
    }
    return plan;
}

}  // namespace kvdepot
