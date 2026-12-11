#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kvdepot {

enum class DataType {
    float32 = 0,
    float16 = 1,
    bfloat16 = 2,
};

struct CacheConfig {
    std::string model_id;
    std::size_t num_layers = 0;
    std::size_t num_kv_heads = 0;
    std::size_t head_dim = 0;
    std::size_t block_tokens = 0;
    DataType dtype = DataType::float16;
    std::size_t max_bytes = 0;

    [[nodiscard]] bool is_valid() const noexcept;
};

// KV depends on both the current block and every token before it.
// The caller defines the payload layout and a model_id covering model revisions.
struct BlockKey {
    std::string model_id;
    DataType dtype = DataType::float16;
    std::uint32_t num_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t block_tokens = 0;
    std::uint32_t layer_index = 0;
    std::uint64_t token_start = 0;
    std::vector<std::int32_t> tokens;
    std::vector<std::int32_t> prefix_tokens;

    [[nodiscard]] bool is_valid() const noexcept;
    friend bool operator==(const BlockKey& left, const BlockKey& right) noexcept;
};

struct BlockKeyHash {
    using Function = std::uint64_t (*)(const BlockKey&) noexcept;

    // An override supports testing collisions through the real store index.
    Function override_hash = nullptr;
    [[nodiscard]] std::size_t operator()(const BlockKey& key) const noexcept;
};

// FNV-1a over a fixed, length-delimited little-endian encoding. Not cryptographic.
[[nodiscard]] std::uint64_t stable_block_hash(const BlockKey& key) noexcept;

using ByteBuffer = std::vector<std::byte>;

}  // namespace kvdepot
