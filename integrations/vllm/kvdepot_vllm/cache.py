"""Own C++ payloads and publish only complete, still-resident layer groups."""

import _kvdepot as native


class BlockCache:
    def __init__(self, config: native.CacheConfig):
        self.config = config
        self.store = native.HostStore(config.max_bytes)
        self._candidates = {}

    def keys(self, tokens: list[int]) -> list[native.BlockKey]:
        return native.make_block_keys(self.config, tokens)

    def group_keys(self, tokens: list[int]) -> list[native.BlockKey]:
        """Build one lookup key per block whose payload contains all layers."""
        return native.make_block_group_keys(self.config, tokens)

    def put_block(self, prefix: list[int], keys: list[native.BlockKey],
                  payloads: list[object]) -> bool:
        """Publish after all layers commit; partial eviction is never a hit."""
        if len(keys) != self.config.num_layers or len(payloads) != len(keys):
            raise ValueError("A block must include every layer")
        buffers = [memoryview(payload).cast("B") for payload in payloads]
        byte_sizes = [buffer.nbytes for buffer in buffers]
        if len(set(byte_sizes)) != 1 or byte_sizes[0] == 0:
            raise ValueError("Every layer payload in a block must have the same size")
        group_bytes = sum(byte_sizes)
        if group_bytes > self.store.capacity_bytes:
            return False
        slab = bytearray().join(buffers)
        statuses = self.store.put_many(keys, slab, list(range(0, group_bytes, byte_sizes[0])),
                                       byte_sizes[0], len(keys))
        if any(status != native.PutStatus.inserted for status in statuses):
            raise RuntimeError("HostStore rejected a complete KV block group")
        self._candidates[tuple(prefix)] = keys[0]
        self.inventory()  # Bound metadata growth along with payload eviction.
        return True

    def put_many(self, prefixes: list[list[int]], keys: list[native.BlockKey],
                 staging: object, offsets: list[int], payload_bytes: int,
                 group_entries: int) -> bool:
        if len(keys) != len(offsets) or len(keys) != len(prefixes) * self.config.num_layers:
            raise ValueError("Batch key, offset and prefix counts do not match")
        slab = staging.numpy() if hasattr(staging, "numpy") else staging
        # A slab is an immutable ownership group. Remove an older block group
        # before publishing a replacement batch so HostStore can keep the
        # group-level LRU and ownership invariants explicit.
        for block_start in range(0, len(keys), self.config.num_layers):
            first_key = keys[block_start]
            if self.store.contains_group(first_key, self.config.num_layers):
                self.store.erase(first_key)
        statuses = self.store.put_many(keys, slab, offsets, payload_bytes, group_entries)
        if any(status not in (native.PutStatus.inserted, native.PutStatus.replaced)
               for status in statuses):
            raise RuntimeError("HostStore rejected a batched KV payload")
        for prefix, block_start in zip(prefixes, range(0, len(keys), self.config.num_layers)):
            self._candidates[tuple(prefix)] = keys[block_start]
        self.inventory()
        return True

    def inventory(self) -> tuple[tuple[int, ...], ...]:
        self._candidates = {
            prefix: key for prefix, key in self._candidates.items()
            if self.store.contains_group(key, self.config.num_layers)
        }
        return tuple(self._candidates)

    def copy_many_to(self, keys: list[native.BlockKey], destination: object,
                     bytes_per_payload: int) -> list[int]:
        buffer = destination.numpy() if hasattr(destination, "numpy") else destination
        copied = self.store.copy_many_to_buffer(keys, buffer, bytes_per_payload)
        if any(size == 0 for size in copied):
            # Scheduling has already skipped prefill. Continuing would use
            # uninitialized KV, so fail the step instead of pretending a miss.
            raise RuntimeError("Advertised KV block is no longer resident")
        if any(size != bytes_per_payload for size in copied):
            raise RuntimeError("Cached KV payload has the wrong byte size")
        return copied

    def copy_groups_to(self, first_keys: list[native.BlockKey], destination: object,
                       bytes_per_layer: int) -> list[int]:
        """Copy each all-layer block group into layer-major staging."""
        buffer = destination.numpy() if hasattr(destination, "numpy") else destination
        copied = self.store.copy_groups_to_buffer(
            first_keys, buffer, bytes_per_layer, self.config.num_layers
        )
        expected_bytes = bytes_per_layer * self.config.num_layers
        if any(size == 0 for size in copied):
            raise RuntimeError("Advertised KV block group is no longer resident")
        if any(size != expected_bytes for size in copied):
            raise RuntimeError("Cached KV group has the wrong byte size")
        return copied

    def read_block(self, keys: list[native.BlockKey]) -> list[native.OwnedPayload]:
        """Return owned snapshots for diagnostics and compatibility tests."""
        payloads = [self.store.get_view(key) for key in keys]
        if any(payload is None for payload in payloads):
            raise RuntimeError("Advertised KV block is no longer resident")
        return payloads


def matched_tokens(
    inventory: set[tuple[int, ...]], tokens: list[int], block_size: int,
    start_token: int = 0,
) -> int:
    """Return the host hit length after a block-aligned GPU prefix."""
    end = 0
    for candidate in range(start_token + block_size, len(tokens), block_size):
        if tuple(tokens[:candidate]) not in inventory:
            break
        end = candidate
    return max(end - start_token, 0)
