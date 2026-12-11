#include "kvdepot/host_store.hpp"

#include <iterator>
#include <utility>

namespace kvdepot {

HostStore::HostStore(std::size_t capacity_bytes, BlockKeyHash hash)
    : capacity_bytes_(capacity_bytes), index_(0, hash) {}

PutStatus HostStore::put(BlockKey key, ByteBuffer payload) {
    if (!key.is_valid()) {
        return PutStatus::rejected_invalid_key;
    }
    if (payload.size() > capacity_bytes_) {
        return PutStatus::rejected_too_large;
    }

    const std::size_t incoming_bytes = payload.size();
    auto existing = index_.find(key);
    const bool replaced = existing != index_.end();
    if (replaced) {
        bytes_used_ -= existing->second->payload.size();
        entries_.erase(existing->second);
        index_.erase(existing);
    }

    evict_until_fits(incoming_bytes);
    entries_.push_front(Entry{std::move(key), std::move(payload)});
    index_.emplace(entries_.front().key, entries_.begin());
    bytes_used_ += incoming_bytes;
    return replaced ? PutStatus::replaced : PutStatus::inserted;
}

std::optional<ByteBuffer> HostStore::get(const BlockKey& key) {
    const auto found = index_.find(key);
    if (found == index_.end()) {
        return std::nullopt;
    }

    touch(found->second);
    return found->second->payload;
}

bool HostStore::contains(const BlockKey& key) const noexcept {
    return index_.find(key) != index_.end();
}

bool HostStore::erase(const BlockKey& key) noexcept {
    const auto found = index_.find(key);
    if (found == index_.end()) {
        return false;
    }

    bytes_used_ -= found->second->payload.size();
    entries_.erase(found->second);
    index_.erase(found);
    return true;
}

void HostStore::clear() noexcept {
    entries_.clear();
    index_.clear();
    bytes_used_ = 0;
}

void HostStore::evict_until_fits(std::size_t incoming_bytes) noexcept {
    while (bytes_used_ > capacity_bytes_ - incoming_bytes) {
        auto oldest = std::prev(entries_.end());
        bytes_used_ -= oldest->payload.size();
        index_.erase(oldest->key);
        entries_.erase(oldest);
    }
}

void HostStore::touch(EntryIterator entry) noexcept {
    entries_.splice(entries_.begin(), entries_, entry);
}

}  // namespace kvdepot
