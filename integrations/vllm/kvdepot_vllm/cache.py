"""Own C++ payloads and publish only complete, still-resident layer groups."""

import _kvdepot as native


class BlockCache:
    def __init__(self, config: native.CacheConfig):
        self.config = config
        self.store = native.HostStore(config.max_bytes)
        self._candidates = {}

    def keys(self, tokens: list[int]) -> list[native.BlockKey]:
        return native.make_block_keys(self.config, tokens)

    def put_block(self, prefix: list[int], keys: list[native.BlockKey],
                  payloads: list[object]) -> bool:
        """Publish after all layers commit; partial eviction is never a hit."""
        if len(keys) != self.config.num_layers or len(payloads) != len(keys):
            raise ValueError("A block must include every layer")
        byte_sizes = [getattr(payload, "nbytes", len(payload)) for payload in payloads]
        if sum(byte_sizes) > self.store.capacity_bytes:
            return False
        for key, payload in zip(keys, payloads):
            status = self.store.put_buffer(key, payload)
            if status not in (native.PutStatus.inserted, native.PutStatus.replaced):
                raise RuntimeError(f"HostStore rejected KV payload: {status}")
        self._candidates[tuple(prefix)] = keys
        self.inventory()  # Bound metadata growth along with payload eviction.
        return True

    def put_many(self, prefixes: list[list[int]], keys: list[native.BlockKey],
                 staging: object, offsets: list[int], payload_bytes: int,
                 group_entries: int) -> bool:
        if len(keys) != len(offsets) or len(keys) != len(prefixes) * self.config.num_layers:
            raise ValueError("Batch key, offset and prefix counts do not match")
        slab = staging.numpy() if hasattr(staging, "numpy") else staging
        statuses = self.store.put_many(keys, slab, offsets, payload_bytes, group_entries)
        if any(status not in (native.PutStatus.inserted, native.PutStatus.replaced)
               for status in statuses):
            raise RuntimeError("HostStore rejected a batched KV payload")
        for prefix, block_start in zip(prefixes, range(0, len(keys), self.config.num_layers)):
            self._candidates[tuple(prefix)] = keys[block_start:block_start + self.config.num_layers]
        self.inventory()
        return True

    def inventory(self) -> tuple[tuple[int, ...], ...]:
        self._candidates = {
            prefix: keys for prefix, keys in self._candidates.items()
            if all(self.store.contains(key) for key in keys)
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
