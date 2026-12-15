"""Binding ownership and scheduler inventory contracts; no GPU required."""

import pytest

from kvdepot_vllm.cache import BlockCache, matched_tokens, native


def config(capacity=32):
    result = native.CacheConfig()
    result.model_id = "test-model/revision/logical-HNC"
    result.num_layers = 2
    result.num_kv_heads = 1
    result.head_dim = 1
    result.block_tokens = 2
    result.max_bytes = capacity
    return result


def test_binary_bytes_ownership_and_miss():
    cache = BlockCache(config())
    keys = cache.keys([1, 2])
    payload = bytes([0, 255, 128, 0])
    cache.put_block([1, 2], keys, [payload, b"abcd"])
    snapshot = cache.read_block(keys)
    cache.store.clear()
    assert [bytes(item) for item in snapshot] == [payload, b"abcd"]
    assert cache.store.get(keys[0]) is None
    assert bytes(snapshot[0]) == payload
    assert cache.inventory() == ()
    assert cache.store.stats()["bytes_read"] == 8


def test_all_layer_block_group_evicts_atomically():
    cache = BlockCache(config(capacity=12))
    first = cache.keys([1, 2])
    cache.put_block([1, 2], first, [b"aaaa", b"bbbb"])
    second = cache.keys([3, 4])
    cache.put_block([3, 4], second, [b"cccc", b"dddd"])
    # All layer payloads share one block allocation and leave together.
    assert not cache.store.contains(first[0])
    assert not cache.store.contains(first[1])
    assert cache.inventory() == ((3, 4),)
    assert cache.store.bytes_used == 8
    assert cache.store.stats()["evictions"] == 2
    with pytest.raises(RuntimeError, match="no longer resident"):
        cache.read_block(first)


def test_capacity_smaller_than_all_layers_skips_block():
    cache = BlockCache(config(capacity=7))
    assert not cache.put_block([1, 2], cache.keys([1, 2]), [b"aaaa", b"bbbb"])
    assert cache.store.bytes_used == 0
    assert cache.inventory() == ()


def test_native_store_zero_capacity():
    # Key configuration requires a positive budget; HostStore itself supports
    # an independent zero capacity to disable storage.
    key = native.make_block_keys(config(), [1, 2])[0]
    store = native.HostStore(0)
    assert store.put(key, b"aaaa") == native.PutStatus.rejected_too_large
    assert store.get(key) is None
    assert store.bytes_used == 0


def test_buffer_put_copies_input_and_view_owns_snapshot():
    key = native.make_block_keys(config(), [1, 2])[0]
    store = native.HostStore(16)
    source = bytearray(b"\x00\xff\x80\x01")
    assert store.put_buffer(key, source) == native.PutStatus.inserted
    source[:] = b"xxxx"
    snapshot = store.get_view(key)
    store.clear()
    assert snapshot.nbytes == 4
    assert bytes(snapshot) == b"\x00\xff\x80\x01"
    assert bytes(memoryview(snapshot)) == b"\x00\xff\x80\x01"


def test_copy_to_buffer_avoids_snapshot_allocation():
    key = native.make_block_keys(config(), [1, 2])[0]
    store = native.HostStore(16)
    assert store.put(key, b"\x00\xff\x80\x01") == native.PutStatus.inserted
    destination = bytearray(4)
    assert store.copy_to_buffer(key, destination) == 4
    assert bytes(destination) == b"\x00\xff\x80\x01"
    assert store.copy_to_buffer(native.make_block_keys(config(), [9, 10])[0], destination) == 0
    with pytest.raises(ValueError, match="smaller"):
        store.copy_to_buffer(key, bytearray(3))


def test_copy_many_to_buffers_copies_multiple_payloads():
    keys = native.make_block_keys(config(), [1, 2, 3, 4])
    store = native.HostStore(16)
    assert store.put(keys[0], b"aaaa") == native.PutStatus.inserted
    assert store.put(keys[1], b"bbbb") == native.PutStatus.inserted

    destinations = [bytearray(4), bytearray(4)]
    assert store.copy_many_to_buffers(keys[:2], destinations) == [4, 4]
    assert destinations == [bytearray(b"aaaa"), bytearray(b"bbbb")]

    assert store.copy_many_to_buffers([keys[0], keys[2]], destinations) == [4, 0]
    with pytest.raises(ValueError, match="count"):
        store.copy_many_to_buffers(keys[:1], destinations)


def test_copy_many_to_buffer_uses_one_contiguous_destination():
    keys = native.make_block_keys(config(), [1, 2, 3, 4])
    store = native.HostStore(16)
    store.put(keys[0], b"aaaa")
    store.put(keys[1], b"bbbb")
    destination = bytearray(8)
    assert store.copy_many_to_buffer(keys[:2], destination, 4) == [4, 4]
    assert destination == bytearray(b"aaaabbbb")


def test_put_many_owns_shared_slab_and_preserves_lru_accounting():
    keys = native.make_block_keys(config(), [1, 2, 3, 4])
    store = native.HostStore(8)
    slab = bytearray(b"aaaabbbb")
    statuses = store.put_many(keys[:2], slab, [0, 4], 4, 2)
    assert statuses == [native.PutStatus.inserted] * 2
    slab[:] = b"x" * len(slab)

    destination = bytearray(8)
    assert store.copy_many_to_buffer(keys[:2], destination, 4) == [4, 4]
    assert destination == bytearray(b"aaaabbbb")
    assert store.bytes_used == 8

    assert store.get(keys[0]) == b"aaaa"
    with pytest.raises(ValueError, match="shared group"):
        store.put(keys[0], b"xxxx")
    assert store.bytes_used == 8
    assert store.erase(keys[0])
    assert store.bytes_used == 0

    store.put_many(keys[:2], bytearray(b"aaaabbbb"), [0, 4], 4, 2)
    store.put(keys[2], b"cccc")
    # A shared slab is evicted as one storage group so no entry keeps a
    # partially retained backing allocation alive.
    assert store.get(keys[0]) is None
    assert store.get(keys[1]) is None
    assert store.stats()["evictions"] == 2


def test_grouped_copy_uses_one_key_and_writes_layer_major():
    keys = native.make_block_keys(config(), [1, 2, 3, 4])
    store = native.HostStore(16)
    store.put_many(keys, bytearray(b"aaaabbbbccccdddd"), [0, 4, 8, 12], 4, 2)
    first_keys = [keys[0], keys[2]]
    assert all(store.contains_group(key, 2) for key in first_keys)

    destination = bytearray(16)
    copied = store.copy_groups_to_buffer(first_keys, destination, 4, 2)
    assert copied == [8, 8]
    assert destination == bytearray(b"aaaaccccbbbbdddd")
    assert store.stats()["bytes_read"] == 16


def test_grouped_copy_reports_miss_and_rejects_wrong_group_size():
    keys = native.make_block_keys(config(), [1, 2])
    store = native.HostStore(8)
    store.put_many(keys, bytearray(b"aaaabbbb"), [0, 4], 4, 2)
    missing = native.make_block_group_keys(config(), [9, 10])[0]
    assert not store.contains_group(missing, 2)
    assert store.copy_groups_to_buffer([missing], bytearray(8), 4, 2) == [0]
    with pytest.raises(ValueError, match="member zero"):
        store.copy_groups_to_buffer([keys[1]], bytearray(8), 4, 2)
    with pytest.raises(ValueError, match="smaller"):
        store.copy_groups_to_buffer([keys[0]], bytearray(7), 4, 2)


def test_grouped_copy_refreshes_lru_for_every_layer_member():
    keys = native.make_block_keys(config(), [1, 2, 3, 4])
    store = native.HostStore(12)
    store.put_many(keys[:2], bytearray(b"aaaabbbb"), [0, 4], 4, 2)
    store.put(keys[2], b"cccc")

    assert store.copy_groups_to_buffer([keys[0]], bytearray(8), 4, 2) == [8]
    store.put(keys[3], b"dddd")

    assert store.contains(keys[0]) and store.contains(keys[1])
    assert not store.contains(keys[2])


def test_group_keys_identify_one_all_layer_payload_per_block():
    keys = native.make_block_keys(config(), [1, 2, 3, 4, 5])
    group_keys = native.make_block_group_keys(config(), [1, 2, 3, 4, 5])
    assert len(group_keys) == 2
    assert [(key.layer_index, key.token_start) for key in group_keys] == [(0, 0), (0, 2)]
    assert [(key.layer_index, key.token_start) for key in (keys[0], keys[2])] == [
        (0, 0), (0, 2),
    ]


def test_put_many_rejects_invalid_slab_views():
    keys = native.make_block_keys(config(), [1, 2, 3, 4])
    store = native.HostStore(16)
    with pytest.raises(ValueError, match="exceed"):
        store.put_many(keys[:2], bytearray(7), [0, 4], 4, 2)


def test_prefix_identity_and_last_token_recomputation():
    cache = BlockCache(config())
    tokens = [1, 2, 3, 4]
    keys = cache.keys(tokens)
    cache.put_block(tokens[:2], keys[:2], [b"aaaa", b"bbbb"])
    cache.put_block(tokens, keys[2:], [b"cccc", b"dddd"])
    inventory = set(cache.inventory())
    assert matched_tokens(inventory, tokens, 2) == 2
    assert matched_tokens(inventory, tokens + [5], 2) == 4
    assert matched_tokens(inventory, tokens + [5], 2, start_token=2) == 2
    assert matched_tokens(inventory, tokens + [5], 2, start_token=4) == 0
    assert matched_tokens(inventory, [1, 2, 9, 4, 5], 2) == 2
    assert matched_tokens(inventory, [9, 2, 3, 4, 5], 2) == 0
    assert matched_tokens({tuple(tokens)}, tokens + [5], 2) == 0
    assert matched_tokens(inventory, [], 2) == 0
    assert native.plan_prefix(cache.store, cache.config, tokens + [5]).cached_tokens == 4
    # Matching the current block alone cannot substitute for matching its past.
    assert native.plan_prefix(cache.store, cache.config, [9, 2, 3, 4, 5]).cached_tokens == 0


def test_invalid_config_and_token_range():
    invalid = config()
    invalid.num_layers = 0
    with pytest.raises(ValueError):
        native.make_block_keys(invalid, [1, 2])
    with pytest.raises((TypeError, OverflowError)):
        native.make_block_keys(config(), [2**40, 2])
