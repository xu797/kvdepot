#include "kvdepot/types.hpp"

#include <functional>
#include <limits>

namespace kvdepot {
namespace {

bool valid_dtype(DataType dtype) noexcept {
    return dtype == DataType::float32 || dtype == DataType::float16 || dtype == DataType::bfloat16;
}

void hash_byte(std::uint64_t& hash, std::uint8_t value) noexcept {
    hash ^= value;
    hash *= UINT64_C(1099511628211);
}

void hash_integer(std::uint64_t& hash, std::uint64_t value) noexcept {
    for (unsigned int shift = 0; shift < 64; shift += 8) {
        hash_byte(hash, static_cast<std::uint8_t>(value >> shift));
    }
}

void hash_tokens(std::uint64_t& hash, const std::vector<std::int32_t>& tokens) noexcept {
    hash_integer(hash, tokens.size());
    for (const auto token : tokens) {
        hash_integer(hash, static_cast<std::uint32_t>(token));
    }
}

std::uint64_t mix_hash(std::uint64_t value) noexcept {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

void combine_hash(std::uint64_t& hash, std::uint64_t value) noexcept {
    hash = mix_hash(hash ^ (mix_hash(value) + UINT64_C(0x9e3779b97f4a7c15)));
}

}  // namespace

bool CacheConfig::is_valid() const noexcept {
    constexpr auto max_field = std::numeric_limits<std::uint32_t>::max();
    return !model_id.empty() && num_layers > 0 && num_kv_heads > 0 && head_dim > 0 &&
           block_tokens > 0 && max_bytes > 0 && valid_dtype(dtype) && num_layers <= max_field &&
           num_kv_heads <= max_field && head_dim <= max_field && block_tokens <= max_field;
}

bool BlockKey::is_valid() const noexcept {
    return !model_id.empty() && num_kv_heads > 0 && head_dim > 0 && block_tokens > 0 &&
           !tokens.empty() && tokens.size() <= block_tokens && valid_dtype(dtype) &&
           prefix_tokens.size() == token_start;
}

bool operator==(const BlockKey& left, const BlockKey& right) noexcept {
    return left.model_id == right.model_id && left.dtype == right.dtype &&
           left.num_kv_heads == right.num_kv_heads && left.head_dim == right.head_dim &&
           left.block_tokens == right.block_tokens && left.layer_index == right.layer_index &&
           left.token_start == right.token_start && left.tokens == right.tokens &&
           left.prefix_tokens == right.prefix_tokens;
}

std::size_t BlockKeyHash::operator()(const BlockKey& key) const noexcept {
    if (override_hash) {
        return static_cast<std::size_t>(override_hash(key));
    }

    // This hash is only for the in-memory index. Keep stable_block_hash()
    // separate for callers that need a reproducible fingerprint. The index
    // intentionally samples fields. Full equality remains authoritative, so
    // omitted fields can only increase collisions.
    std::uint64_t hash = key.token_start;
    combine_hash(hash, key.layer_index);
    combine_hash(hash, key.tokens.size());
    if (!key.tokens.empty()) {
        combine_hash(hash, static_cast<std::uint32_t>(key.tokens.front()));
        combine_hash(hash, static_cast<std::uint32_t>(key.tokens.back()));
    }
    combine_hash(hash, key.prefix_tokens.size());
    if (!key.prefix_tokens.empty()) {
        combine_hash(hash, static_cast<std::uint32_t>(key.prefix_tokens.front()));
        combine_hash(hash, static_cast<std::uint32_t>(key.prefix_tokens.back()));
    }
    return static_cast<std::size_t>(hash);
}

std::uint64_t stable_block_hash(const BlockKey& key) noexcept {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    hash_integer(hash, 1);  // Encoding version.
    hash_integer(hash, key.model_id.size());
    for (const auto value : key.model_id) {
        hash_byte(hash, static_cast<std::uint8_t>(value));
    }
    hash_integer(hash, static_cast<std::uint64_t>(key.dtype));
    hash_integer(hash, key.num_kv_heads);
    hash_integer(hash, key.head_dim);
    hash_integer(hash, key.block_tokens);
    hash_integer(hash, key.layer_index);
    hash_integer(hash, key.token_start);
    hash_tokens(hash, key.tokens);
    hash_tokens(hash, key.prefix_tokens);
    return hash;
}

}  // namespace kvdepot
