#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kvdepot {

enum class DataType {
    float32,
    float16,
    bfloat16,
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

// A BlockKey identifies a token sequence at a given layer and token offset.
// The caller defines the payload layout; stage 1 stores it as owned bytes.
struct BlockKey {
    std::string model_id;
    DataType dtype = DataType::float16;
    std::uint32_t num_kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t block_tokens = 0;
    std::uint32_t layer_index = 0;
    std::uint64_t token_start = 0;
    std::vector<std::int32_t> tokens;

    [[nodiscard]] bool is_valid() const noexcept;
    friend bool operator==(const BlockKey& left, const BlockKey& right) noexcept;
};

struct BlockKeyHash {
    [[nodiscard]] std::size_t operator()(const BlockKey& key) const noexcept;
};

using ByteBuffer = std::vector<std::byte>;

}  // namespace kvdepot
