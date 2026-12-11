#pragma once

#include <cstddef>
#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

#include "kvdepot/types.hpp"

namespace kvdepot {

enum class PutStatus {
    inserted,
    replaced,
    rejected_invalid_key,
    rejected_too_large,
};

class HostStore {
   public:
    explicit HostStore(std::size_t capacity_bytes, BlockKeyHash hash = {});

    // The index contains iterators into this store's list and cannot be copied.
    HostStore(const HostStore&) = delete;
    HostStore& operator=(const HostStore&) = delete;

    // Takes ownership of payload: lvalues are copied, rvalues can be moved.
    [[nodiscard]] PutStatus put(BlockKey key, ByteBuffer payload);

    // Returns a copy and marks the matching block as most recently used.
    [[nodiscard]] std::optional<ByteBuffer> get(const BlockKey& key);

    // Membership checks do not refresh LRU order.
    [[nodiscard]] bool contains(const BlockKey& key) const noexcept;
    [[nodiscard]] bool erase(const BlockKey& key) noexcept;
    void clear() noexcept;

    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
    [[nodiscard]] std::size_t bytes_used() const noexcept { return bytes_used_; }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }

   private:
    struct Entry {
        BlockKey key;
        ByteBuffer payload;
    };

    using EntryList = std::list<Entry>;
    using EntryIterator = EntryList::iterator;

    void evict_until_fits(std::size_t incoming_bytes) noexcept;
    void touch(EntryIterator entry) noexcept;

    std::size_t capacity_bytes_;
    std::size_t bytes_used_ = 0;
    EntryList entries_;
    std::unordered_map<BlockKey, EntryIterator, BlockKeyHash> index_;
};

}  // namespace kvdepot
