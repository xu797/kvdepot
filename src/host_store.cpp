#include "kvdepot/host_store.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace kvdepot {
namespace {

void add_counter(std::uint64_t& counter, std::uint64_t amount = 1) noexcept {
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    counter = amount > maximum - counter ? maximum : counter + amount;
}

}  // namespace

struct HostStore::Impl {
    struct Entry {
        BlockKey key;
        ByteBuffer payload;
    };
    using EntryList = std::list<Entry>;

    explicit Impl(std::size_t capacity, BlockKeyHash hash)
        : capacity_bytes(capacity), index(0, hash) {}

    void record_lookup(bool hit) noexcept {
        add_counter(counters.lookups);
        add_counter(hit ? counters.hits : counters.misses);
    }

    // The incoming entry is at the front and is not included in bytes_used yet.
    void evict_until_fits(std::size_t incoming_bytes) noexcept {
        while (bytes_used > capacity_bytes - incoming_bytes) {
            const auto oldest = std::prev(entries.end());
            const auto removed_bytes = oldest->payload.size();
            index.erase(oldest->key);
            entries.erase(oldest);
            bytes_used -= removed_bytes;
            add_counter(counters.evictions);
            add_counter(counters.bytes_evicted, removed_bytes);
        }
    }

    std::size_t capacity_bytes;
    std::size_t bytes_used = 0;
    EntryList entries;
    std::unordered_map<BlockKey, EntryList::iterator, BlockKeyHash> index;
    StoreStats counters;
};

HostStore::HostStore(std::size_t capacity_bytes, BlockKeyHash hash)
    : impl_(std::make_unique<Impl>(capacity_bytes, hash)) {}

HostStore::~HostStore() = default;

PutStatus HostStore::put(BlockKey key, ByteBuffer payload) {
    auto& state = *impl_;
    if (!key.is_valid()) {
        add_counter(state.counters.rejections);
        return PutStatus::rejected_invalid_key;
    }
    if (payload.empty()) {
        add_counter(state.counters.rejections);
        return PutStatus::rejected_empty_payload;
    }
    if (payload.size() > state.capacity_bytes) {
        add_counter(state.counters.rejections);
        return PutStatus::rejected_too_large;
    }

    const auto incoming_bytes = payload.size();
    const auto existing = state.index.find(key);
    const bool replaced = existing != state.index.end();
    if (replaced) {
        // All potentially throwing work (argument copies) already completed.
        const auto entry = existing->second;
        state.bytes_used -= entry->payload.size();
        entry->payload.swap(payload);
        state.entries.splice(state.entries.begin(), state.entries, entry);
    } else {
        // Allocate both nodes before evicting. Roll back the list node if the
        // index allocation fails, leaving payloads, LRU and counters untouched.
        state.entries.push_front(Impl::Entry{std::move(key), std::move(payload)});
        try {
            state.index.emplace(state.entries.front().key, state.entries.begin());
        } catch (...) {
            state.entries.pop_front();
            throw;
        }
    }

    state.evict_until_fits(incoming_bytes);
    state.bytes_used += incoming_bytes;
    add_counter(replaced ? state.counters.replacements : state.counters.inserts);
    add_counter(state.counters.bytes_written, incoming_bytes);
    return replaced ? PutStatus::replaced : PutStatus::inserted;
}

std::optional<ByteBuffer> HostStore::get(const BlockKey& key) {
    auto& state = *impl_;
    const auto found = state.index.find(key);
    if (found == state.index.end()) {
        state.record_lookup(false);
        return std::nullopt;
    }

    ByteBuffer result = found->second->payload;
    state.entries.splice(state.entries.begin(), state.entries, found->second);
    state.record_lookup(true);
    add_counter(state.counters.bytes_read, result.size());
    return result;
}

std::size_t HostStore::copy_to(const BlockKey& key,
                               std::span<std::byte> destination) {
    auto& state = *impl_;
    const auto found = state.index.find(key);
    if (found == state.index.end()) {
        state.record_lookup(false);
        return 0;
    }

    const auto& payload = found->second->payload;
    if (destination.size() < payload.size()) {
        throw std::invalid_argument("Destination buffer is smaller than the cached payload");
    }
    std::copy(payload.begin(), payload.end(), destination.begin());
    state.entries.splice(state.entries.begin(), state.entries, found->second);
    state.record_lookup(true);
    add_counter(state.counters.bytes_read, payload.size());
    return payload.size();
}

bool HostStore::contains(const BlockKey& key) const noexcept {
    const bool hit = impl_->index.find(key) != impl_->index.end();
    impl_->record_lookup(hit);
    return hit;
}

bool HostStore::erase(const BlockKey& key) noexcept {
    auto& state = *impl_;
    const auto found = state.index.find(key);
    if (found == state.index.end()) {
        return false;
    }

    state.bytes_used -= found->second->payload.size();
    state.entries.erase(found->second);
    state.index.erase(found);
    return true;
}

void HostStore::clear() noexcept {
    impl_->index.clear();
    impl_->entries.clear();
    impl_->bytes_used = 0;
}

std::size_t HostStore::capacity_bytes() const noexcept { return impl_->capacity_bytes; }
std::size_t HostStore::bytes_used() const noexcept { return impl_->bytes_used; }
std::size_t HostStore::size() const noexcept { return impl_->entries.size(); }
StoreStats HostStore::stats() const noexcept { return impl_->counters; }
void HostStore::reset_stats() noexcept { impl_->counters = {}; }

}  // namespace kvdepot
