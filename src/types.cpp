#include "kvdepot/types.hpp"

#include <functional>

namespace kvdepot {
namespace {

void combine_hash(std::size_t& seed, std::size_t value) noexcept {
    constexpr std::size_t kHashMix = static_cast<std::size_t>(0x9e3779b9U);
    seed ^= value + kHashMix + (seed << 6U) + (seed >> 2U);
}

}  // namespace

bool CacheConfig::is_valid() const noexcept {
    return !model_id.empty() && num_layers > 0 && num_kv_heads > 0 && head_dim > 0 &&
           block_tokens > 0 && max_bytes > 0;
}

bool BlockKey::is_valid() const noexcept {
    return !model_id.empty() && num_kv_heads > 0 && head_dim > 0 && block_tokens > 0 &&
           !tokens.empty() && tokens.size() <= block_tokens;
}

bool operator==(const BlockKey& left, const BlockKey& right) noexcept {
    return left.model_id == right.model_id && left.dtype == right.dtype &&
           left.num_kv_heads == right.num_kv_heads && left.head_dim == right.head_dim &&
           left.block_tokens == right.block_tokens && left.layer_index == right.layer_index &&
           left.token_start == right.token_start && left.tokens == right.tokens;
}

std::size_t BlockKeyHash::operator()(const BlockKey& key) const noexcept {
    std::size_t seed = std::hash<std::string>{}(key.model_id);
    combine_hash(seed, std::hash<int>{}(static_cast<int>(key.dtype)));
    combine_hash(seed, std::hash<std::uint32_t>{}(key.num_kv_heads));
    combine_hash(seed, std::hash<std::uint32_t>{}(key.head_dim));
    combine_hash(seed, std::hash<std::uint32_t>{}(key.block_tokens));
    combine_hash(seed, std::hash<std::uint32_t>{}(key.layer_index));
    combine_hash(seed, std::hash<std::uint64_t>{}(key.token_start));
    for (const auto token : key.tokens) {
        combine_hash(seed, std::hash<std::int32_t>{}(token));
    }
    return seed;
}

}  // namespace kvdepot
