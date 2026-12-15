#include "kvdepot/host_store.hpp"

#include <cstring>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace kvdepot {
namespace {

void add_counter(std::uint64_t& counter, std::uint64_t amount = 1) noexcept {
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    counter = amount > maximum - counter ? maximum : counter + amount;
}

}  // namespace

struct HostStore::Impl {
    struct Entry;
    using EntryList = std::list<Entry>;

    struct Group {
        std::vector<EntryList::iterator> members;
    };

    struct Entry {
        BlockKey key;
        std::shared_ptr<const ByteBuffer> storage;
        std::shared_ptr<const Group> group;
        const std::byte* payload_data = nullptr;
        std::size_t offset = 0;
        std::size_t size = 0;

        [[nodiscard]] const std::byte* data() const noexcept { return payload_data + offset; }
    };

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
            const auto group = oldest->group;
            for (const auto member : group->members) {
                const auto removed_bytes = member->size;
                index.erase(member->key);
                entries.erase(member);
                bytes_used -= removed_bytes;
                add_counter(counters.evictions);
                add_counter(counters.bytes_evicted, removed_bytes);
            }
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
    auto storage = std::make_shared<const ByteBuffer>(std::move(payload));
    auto group = std::make_shared<Impl::Group>();
    group->members.reserve(1);
    const auto existing = state.index.find(key);
    const bool replaced = existing != state.index.end();
    if (replaced) {
        if (existing->second->group->members.size() > 1) {
            throw std::invalid_argument(
                "Cannot replace one payload in a shared group; erase the group first");
        }
        // All potentially throwing work (argument copies) already completed.
        const auto entry = existing->second;
        group->members.push_back(entry);
        state.bytes_used -= entry->size;
        entry->storage = std::move(storage);
        entry->group = std::move(group);
        entry->payload_data = entry->storage->data();
        entry->offset = 0;
        entry->size = incoming_bytes;
        state.entries.splice(state.entries.begin(), state.entries, entry);
    } else {
        // Allocate both nodes before evicting. Roll back the list node if the
        // index allocation fails, leaving payloads, LRU and counters untouched.
        const auto* payload_data = storage->data();
        state.entries.push_front(Impl::Entry{std::move(key), std::move(storage), group,
                                             payload_data, 0, incoming_bytes});
        try {
            group->members.push_back(state.entries.begin());
            state.index.emplace(state.entries.front().key, state.entries.begin());
        } catch (...) {
            group->members.clear();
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

std::vector<PutStatus> HostStore::put_many(std::vector<BlockKey> keys,
                                           std::span<const std::byte> slab,
                                           std::span<const std::size_t> offsets,
                                           std::size_t payload_bytes, std::size_t group_entries) {
    if (keys.size() != offsets.size()) {
        throw std::invalid_argument("Key and offset counts must match");
    }
    if (keys.empty()) {
        return {};
    }
    if (payload_bytes == 0 || group_entries == 0 || keys.size() % group_entries != 0 ||
        payload_bytes > impl_->capacity_bytes ||
        keys.size() > impl_->capacity_bytes / payload_bytes) {
        auto& counters = impl_->counters;
        add_counter(counters.rejections, keys.size());
        return std::vector<PutStatus>(keys.size(), payload_bytes == 0
                                                       ? PutStatus::rejected_empty_payload
                                                       : PutStatus::rejected_too_large);
    }
    if (payload_bytes > slab.size() ||
        payload_bytes > std::numeric_limits<std::size_t>::max() / keys.size() ||
        slab.size() != payload_bytes * keys.size()) {
        throw std::invalid_argument("Payload views exceed the backing slab");
    }
    std::vector<bool> occupied(keys.size(), false);
    for (std::size_t index = 0; index < offsets.size(); ++index) {
        if (offsets[index] % payload_bytes != 0 || offsets[index] / payload_bytes >= keys.size() ||
            occupied[offsets[index] / payload_bytes]) {
            throw std::invalid_argument("Payload views exceed the backing slab");
        }
        occupied[offsets[index] / payload_bytes] = true;
    }
    std::unordered_set<BlockKey, BlockKeyHash> unique_keys;
    unique_keys.reserve(keys.size());
    for (const auto& key : keys) {
        if (!key.is_valid()) {
            throw std::invalid_argument("Batch contains an invalid key");
        }
        if (!unique_keys.insert(key).second) {
            throw std::invalid_argument("Batch contains a duplicate key");
        }
    }

    auto& state = *impl_;
    const auto total_bytes = payload_bytes * keys.size();
    for (const auto& key : keys) {
        if (state.index.find(key) != state.index.end()) {
            throw std::invalid_argument("Batch keys must not already exist in HostStore");
        }
    }
    std::vector<PutStatus> statuses(keys.size(), PutStatus::inserted);
    std::vector<std::shared_ptr<Impl::Group>> groups;
    std::vector<std::shared_ptr<const ByteBuffer>> storages;
    groups.reserve(keys.size() / group_entries);
    storages.reserve(keys.size() / group_entries);
    for (std::size_t index = 0; index < keys.size() / group_entries; ++index) {
        auto group = std::make_shared<Impl::Group>();
        group->members.reserve(group_entries);
        groups.push_back(std::move(group));
        ByteBuffer group_storage(group_entries * payload_bytes);
        for (std::size_t member = 0; member < group_entries; ++member) {
            const auto key_index = index * group_entries + member;
            std::memcpy(group_storage.data() + member * payload_bytes,
                        slab.data() + offsets[key_index], payload_bytes);
        }
        storages.push_back(std::make_shared<const ByteBuffer>(std::move(group_storage)));
    }
    std::size_t inserted = 0;
    for (std::size_t index = 0; index < keys.size(); ++index) {
        bool entry_added = false;
        try {
            state.entries.push_front(
                Impl::Entry{std::move(keys[index]), storages[index / group_entries],
                            groups[index / group_entries], storages[index / group_entries]->data(),
                            (index % group_entries) * payload_bytes, payload_bytes});
            entry_added = true;
            groups[index / group_entries]->members.push_back(state.entries.begin());
            const auto [_, was_inserted] =
                state.index.emplace(state.entries.front().key, state.entries.begin());
            if (!was_inserted) {
                throw std::invalid_argument("Batch key already exists in HostStore");
            }
        } catch (...) {
            if (entry_added) {
                groups[index / group_entries]->members.pop_back();
                state.entries.pop_front();
            }
            while (inserted > 0) {
                --inserted;
                groups[inserted / group_entries]->members.pop_back();
                state.index.erase(state.entries.front().key);
                state.entries.pop_front();
            }
            throw;
        }
        ++inserted;
    }

    state.evict_until_fits(total_bytes);
    state.bytes_used += total_bytes;
    add_counter(state.counters.inserts, keys.size());
    add_counter(state.counters.bytes_written, total_bytes);
    return statuses;
}

std::vector<std::size_t> HostStore::copy_groups_to(const std::vector<BlockKey>& first_keys,
                                                   std::span<std::byte> destination,
                                                   std::size_t bytes_per_member,
                                                   std::size_t group_entries) {
    if (bytes_per_member == 0 || group_entries == 0 ||
        group_entries > std::numeric_limits<std::size_t>::max() / bytes_per_member) {
        throw std::invalid_argument("Invalid shared-group payload geometry");
    }
    const auto group_bytes = bytes_per_member * group_entries;
    if (!first_keys.empty() &&
        first_keys.size() > std::numeric_limits<std::size_t>::max() / group_bytes) {
        throw std::invalid_argument("Shared-group batch size overflows");
    }
    const auto required_bytes = first_keys.size() * group_bytes;
    if (destination.size() < required_bytes) {
        throw std::invalid_argument("Destination buffer is smaller than the group batch");
    }

    auto& state = *impl_;
    std::vector<std::size_t> copied(first_keys.size(), 0);
    const auto group_count = first_keys.size();
    for (std::size_t group_index = 0; group_index < group_count; ++group_index) {
        const auto found = state.index.find(first_keys[group_index]);
        if (found == state.index.end()) {
            add_counter(state.counters.lookups, group_entries);
            add_counter(state.counters.misses, group_entries);
            continue;
        }

        const auto entry = found->second;
        if (!entry->group || entry->group->members.size() != group_entries || entry->offset != 0 ||
            entry->size != bytes_per_member || entry->storage->size() != group_bytes) {
            throw std::invalid_argument("Key does not identify member zero of a matching group");
        }
        for (std::size_t member = 0; member < group_entries; ++member) {
            const auto* source = entry->storage->data() + member * bytes_per_member;
            auto* target =
                destination.data() + (member * group_count + group_index) * bytes_per_member;
            std::memcpy(target, source, bytes_per_member);
        }
        for (const auto member : entry->group->members) {
            state.entries.splice(state.entries.begin(), state.entries, member);
        }
        add_counter(state.counters.lookups, group_entries);
        add_counter(state.counters.hits, group_entries);
        add_counter(state.counters.bytes_read, group_bytes);
        copied[group_index] = group_bytes;
    }
    return copied;
}

std::optional<ByteBuffer> HostStore::get(const BlockKey& key) {
    auto& state = *impl_;
    const auto found = state.index.find(key);
    if (found == state.index.end()) {
        state.record_lookup(false);
        return std::nullopt;
    }

    const auto& entry = *found->second;
    ByteBuffer result(entry.data(), entry.data() + entry.size);
    state.entries.splice(state.entries.begin(), state.entries, found->second);
    state.record_lookup(true);
    add_counter(state.counters.bytes_read, entry.size);
    return result;
}

std::size_t HostStore::copy_to(const BlockKey& key, std::span<std::byte> destination) {
    auto& state = *impl_;
    const auto found = state.index.find(key);
    if (found == state.index.end()) {
        state.record_lookup(false);
        return 0;
    }

    const auto& entry = *found->second;
    if (destination.size() < entry.size) {
        throw std::invalid_argument("Destination buffer is smaller than the cached payload");
    }
    std::memcpy(destination.data(), entry.data(), entry.size);
    state.entries.splice(state.entries.begin(), state.entries, found->second);
    state.record_lookup(true);
    add_counter(state.counters.bytes_read, entry.size);
    return entry.size;
}

bool HostStore::contains(const BlockKey& key) const noexcept {
    const bool hit = impl_->index.find(key) != impl_->index.end();
    impl_->record_lookup(hit);
    return hit;
}

bool HostStore::contains_group(const BlockKey& first_key,
                               std::size_t group_entries) const noexcept {
    const auto found = impl_->index.find(first_key);
    const bool hit = found != impl_->index.end() && found->second->group &&
                     found->second->group->members.size() == group_entries &&
                     found->second->offset == 0;
    impl_->record_lookup(hit);
    return hit;
}

bool HostStore::erase(const BlockKey& key) noexcept {
    auto& state = *impl_;
    const auto found = state.index.find(key);
    if (found == state.index.end()) {
        return false;
    }

    const auto group = found->second->group;
    for (const auto member : group->members) {
        state.bytes_used -= member->size;
        state.index.erase(member->key);
        state.entries.erase(member);
    }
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
