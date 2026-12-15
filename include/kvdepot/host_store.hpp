#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "kvdepot/types.hpp"

namespace kvdepot {

enum class PutStatus {
    inserted,
    replaced,
    rejected_invalid_key,
    rejected_empty_payload,
    rejected_too_large,
};

// Cumulative counters for completed operations, saturating at UINT64_MAX.
// contains/get count as lookups; thrown operations do not change counters.
struct StoreStats {
    std::uint64_t lookups = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t inserts = 0;
    std::uint64_t replacements = 0;
    std::uint64_t rejections = 0;
    std::uint64_t bytes_written = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t evictions = 0;
    std::uint64_t bytes_evicted = 0;

    friend bool operator==(const StoreStats&, const StoreStats&) = default;
};

// Single-threaded: externally synchronize all access, including const queries.
// Capacity accounts for payload bytes only, not key/container memory.
class HostStore {
   public:
    // Zero capacity disables storage. Construction may throw std::bad_alloc.
    // A custom hash must be deterministic and consistent with key equality.
    explicit HostStore(std::size_t capacity_bytes, BlockKeyHash hash = {});
    ~HostStore();

    HostStore(const HostStore&) = delete;
    HostStore& operator=(const HostStore&) = delete;
    HostStore(HostStore&&) = delete;
    HostStore& operator=(HostStore&&) = delete;

    // Takes key/payload by value: lvalues copy, rvalues transfer ownership.
    // Rejects invalid keys, then empty payloads, then oversized payloads.
    // Rejection preserves entries/LRU; allocation failure preserves all store state.
    // Caller arguments passed with std::move may be consumed even on rejection.
    [[nodiscard]] PutStatus put(BlockKey key, ByteBuffer payload);

    // Stores several payload views in one owned byte slab. Keys keep separate
    // index entries and byte accounting, but form one eviction group: erasing
    // or evicting any member removes the whole group and releases the slab.
    // Replacing one member with put() is rejected; erase the group first.
    [[nodiscard]] std::vector<PutStatus> put_many(std::vector<BlockKey> keys,
                                                  std::span<const std::byte> slab,
                                                  std::span<const std::size_t> offsets,
                                                  std::size_t payload_bytes,
                                                  std::size_t group_entries);

    // Copies complete shared groups into a layer-major destination. Each key
    // identifies member zero of one group; members are copied from the shared
    // slab without repeating an index lookup for every layer.
    [[nodiscard]] std::vector<std::size_t> copy_groups_to(const std::vector<BlockKey>& first_keys,
                                                          std::span<std::byte> destination,
                                                          std::size_t bytes_per_member,
                                                          std::size_t group_entries);

    // Returns an independent copy, refreshing LRU only after a successful copy.
    // A miss returns nullopt. Allocation failure preserves all store state.
    [[nodiscard]] std::optional<ByteBuffer> get(const BlockKey& key);

    // Copies a hit directly into caller-owned writable storage. The destination
    // must be large enough; a miss returns zero. A successful copy refreshes LRU
    // and increments bytes_read without allocating a temporary payload.
    [[nodiscard]] std::size_t copy_to(const BlockKey& key, std::span<std::byte> destination);

    // Records a lookup but does not refresh LRU order or allocate payloads.
    [[nodiscard]] bool contains(const BlockKey& key) const noexcept;
    // Checks an intact shared group with one index lookup.
    [[nodiscard]] bool contains_group(const BlockKey& first_key,
                                      std::size_t group_entries) const noexcept;
    // Explicit deletion does not count as eviction.
    [[nodiscard]] bool erase(const BlockKey& key) noexcept;
    // Clears entries; cumulative counters remain until reset_stats().
    void clear() noexcept;

    [[nodiscard]] std::size_t capacity_bytes() const noexcept;
    [[nodiscard]] std::size_t bytes_used() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] StoreStats stats() const noexcept;
    void reset_stats() noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace kvdepot
