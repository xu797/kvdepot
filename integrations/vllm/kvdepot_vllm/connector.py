"""Batched KV reuse for vLLM 0.35.0.

The worker owns the only payload store. Complete prompt prefills in one step
share a low-priority H2D stream, while each prefill keeps its staging storage
alive until its layer events complete.
"""

from dataclasses import dataclass, field
import importlib.metadata
import json
import time

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from .cache import BlockCache, matched_tokens, native


@dataclass
class Prefill:
    tokens: list[int]
    block_ids: list[int]
    local_tokens: int
    load_tokens: int


@dataclass
class StepMetadata(KVConnectorMetadata):
    prefills: list[Prefill] = field(default_factory=list)


@dataclass
class WorkerMetadata(KVConnectorWorkerMetadata):
    inventory: tuple[tuple[int, ...], ...]

    def aggregate(self, other):
        raise RuntimeError("KvDepotConnector supports exactly one worker")


class KvDepotConnector(KVConnectorBase_V1):
    _cache_hit_source = CacheHitSource.HOST

    @property
    def requires_kv_delivery(self):
        return False

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self._validate_config(vllm_config, kv_cache_config)
        group = kv_cache_config.kv_cache_groups[0]
        self.block_size = group.block_size
        self.layer_names = sorted(group.layer_names)
        self.inventory = set()
        self.pending_loads = {}
        self.gpu_caches = {}
        self.pinned_staging = None
        self.active_staging = []
        self.load_stream = None
        self.load_events = []
        self.cache = None
        self.saved_bytes = 0
        self.restored_bytes = 0
        self.verified_bytes = 0
        self.gpu_prefix_tokens = 0
        self.prefill_requests = 0
        self.prefill_steps = 0
        self.max_prefills_per_step = 0
        self.prefill_batch_sizes = {}
        self.load_wall_ns = 0
        self.load_phase_ns = {
            "key_build": 0,
            "host_copy": 0,
            "h2d_enqueue": 0,
            "h2d_device": 0,
        }
        self.load_device_events = []
        self.save_wall_ns = 0
        self.layout = {}

        extra = self._kv_transfer_config.kv_connector_extra_config
        if set(extra) - {"capacity_bytes", "verify_restores"}:
            raise ValueError("Unknown kvdepot connector option")
        capacity = extra.get("capacity_bytes", 64 * 1024 * 1024)
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity_bytes must be a positive integer")
        self.verify_restores = extra.get("verify_restores", False)
        if type(self.verify_restores) is not bool:
            raise ValueError("verify_restores must be a boolean")
        self.capacity = capacity
        if role == KVConnectorRole.WORKER:
            spec = group.kv_cache_specs[self.layer_names[0]]
            config = native.CacheConfig()
            # The cache is engine-local and never persists across model loads.
            # Include the model config and layer ordering in its namespace.
            config.model_id = json.dumps({
                "model": vllm_config.model_config.model,
                "hf_config": vllm_config.model_config.hf_config.to_dict(),
                "layers": self.layer_names,
                "payload": "vllm-0.35.0/logical-HNC/fp16",
            }, sort_keys=True)
            config.num_layers = len(self.layer_names)
            config.num_kv_heads = spec.num_kv_heads
            config.head_dim = spec.head_size
            config.block_tokens = self.block_size
            config.max_bytes = capacity
            self.cache = BlockCache(config)

    @staticmethod
    def _validate_config(config, kv_config):
        if importlib.metadata.version("vllm") != "0.35.0":
            raise ValueError("KvDepotConnector requires vLLM 0.35.0")
        parallel = config.parallel_config
        if any(getattr(parallel, name) != 1 for name in (
            "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
            "decode_context_parallel_size", "prefill_context_parallel_size",
        )):
            raise ValueError("KvDepotConnector requires a single GPU worker")
        scheduler = config.scheduler_config
        if (scheduler.max_num_seqs < 1 or scheduler.async_scheduling
                or scheduler.enable_chunked_prefill
                or not scheduler.disable_hybrid_kv_cache_manager):
            raise ValueError(
                "Require max_num_seqs>=1, async_scheduling=False, "
                "enable_chunked_prefill=False, disable_hybrid_kv_cache_manager=True"
            )
        model = config.model_config
        if (model.hf_config.model_type != "qwen2" or model.dtype != torch.float16
                or not model.enforce_eager or model.quantization is not None
                or config.speculative_config is not None
                or config.lora_config is not None):
            raise ValueError("Only eager FP16 Qwen2 without quantization, LoRA or speculation is supported")
        if not config.cache_config.enable_prefix_caching:
            raise ValueError("Enable vLLM prefix caching for the GPU-first cache tier")
        if config.attention_config.backend.name != "FLASH_ATTN":
            raise ValueError("KvDepotConnector requires FLASH_ATTN")
        if (len(kv_config.kv_cache_groups) != 1 or kv_config.needs_kv_cache_zeroing
                or kv_config.kv_cache_groups[0].sliding_window_reach != 0):
            raise ValueError("Only one dense full-attention KV group is supported")
        group = kv_config.kv_cache_groups[0]
        specs = group.distinct_specs
        if len(specs) != 1:
            raise ValueError("All layers must have identical KV specifications")
        spec = specs[0]
        if (not isinstance(spec, AttentionSpec) or spec.dtype != torch.float16
                or spec.kv_quant_mode != KVQuantMode.NONE
                or spec.head_size_v != spec.head_size or spec.tokens_per_state != 1
                or spec.num_head_slots is not None or spec.state_content_bytes is not None):
            raise ValueError("Only dense, unquantized FP16 K/V payloads are supported")

    # Scheduler hooks: no payload store is created in this role.
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if (request.prompt_token_ids is None or request.mm_features
                or request.lora_request is not None or request.cache_salt is not None
                or request.prompt_embeds is not None):
            raise ValueError("Only unsalted text token requests are supported")
        if (request.kv_transfer_params is not None
                or (request.sampling_params is not None
                    and request.sampling_params.prompt_logprobs is not None)):
            raise ValueError("Per-request KV transfer options and prompt logprobs are unsupported")
        if request.num_preemptions:
            raise RuntimeError("Preemption is unsupported")
        # vLLM passes the block-aligned GPU-local hit. Return only the host
        # suffix beyond that prefix, as required by KVConnectorBase_V1.
        self.pending_loads[request.request_id] = {
            "local_tokens": num_computed_tokens,
            "host_tokens": num_computed_tokens + matched_tokens(
                self.inventory, request.prompt_token_ids, self.block_size,
                num_computed_tokens,
            ),
        }
        return max(
            self.pending_loads[request.request_id]["host_tokens"] - num_computed_tokens,
            0,
        ), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pending = self.pending_loads.get(request.request_id)
        if pending is None:
            raise RuntimeError("Missing prefix lookup state for allocated request")
        pending["external_tokens"] = num_external_tokens

    def build_connector_meta(self, scheduler_output):
        if scheduler_output.preempted_req_ids:
            raise RuntimeError("Preemption is unsupported by KvDepotConnector")
        meta = StepMetadata()
        for request in scheduler_output.scheduled_new_reqs:
            tokens = request.prompt_token_ids
            pending = self.pending_loads.pop(request.req_id, None)
            if pending is None:
                raise RuntimeError("Missing prefix lookup state for scheduled request")
            local_tokens = pending["local_tokens"]
            load_tokens = pending.get("external_tokens", 0)
            scheduled = scheduler_output.num_scheduled_tokens[request.req_id]
            if (tokens is None or request.prefill_token_ids != tokens
                    or request.num_computed_tokens != local_tokens + load_tokens
                    or request.num_computed_tokens + scheduled != len(tokens)
                    or local_tokens % self.block_size
                    or load_tokens % self.block_size
                    or len(request.block_ids) != 1):
                raise RuntimeError("Expected one complete prompt prefill in a single step")
            meta.prefills.append(Prefill(
                list(tokens), list(request.block_ids[0]), local_tokens, load_tokens
            ))
        return meta

    def update_connector_output(self, connector_output):
        meta = connector_output.kv_connector_worker_meta
        if meta is not None:
            if not isinstance(meta, WorkerMetadata):
                raise TypeError("Unexpected worker metadata")
            self.inventory = set(meta.inventory)

    def request_finished(self, request, block_ids):
        self.pending_loads.pop(request.request_id, None)
        return False, None

    def reset_cache(self) -> bool:
        """Reset only when vLLM explicitly resets connector state too."""
        if self.role == KVConnectorRole.WORKER and self.cache is not None:
            self.cache.store.clear()
            self.cache._candidates.clear()
            self.saved_bytes = 0
            self.restored_bytes = 0
            self.verified_bytes = 0
            self.gpu_prefix_tokens = 0
            self.prefill_requests = 0
            self.prefill_steps = 0
            self.max_prefills_per_step = 0
            self.prefill_batch_sizes.clear()
            self.load_wall_ns = 0
            for phase in self.load_phase_ns:
                self.load_phase_ns[phase] = 0
            self.load_device_events.clear()
            self.save_wall_ns = 0
            self.load_events.clear()
            self.active_staging.clear()
        self.inventory.clear()
        self.pending_loads.clear()
        return True

    # Worker hooks: synchronous copies retain ownership until completion.
    def register_kv_caches(self, kv_caches):
        if sorted(kv_caches) != self.layer_names or self.cache is None:
            raise ValueError("Registered KV layers differ from the cache specification")
        cfg = self.cache.config
        expected = (self._kv_cache_config.num_blocks, cfg.num_kv_heads,
                    self.block_size, 2 * cfg.head_dim)
        for name in self.layer_names:
            tensor = kv_caches[name]
            if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda"
                    or tensor.dtype != torch.float16 or tuple(tensor.shape) != expected):
                raise ValueError(f"Unsupported KV tensor for {name}; expected {expected}")
            self.layout[name] = {"shape": list(tensor.shape), "stride": list(tensor.stride())}
        if len({t.device for t in kv_caches.values()}) != 1:
            raise ValueError("All KV layers must be on one device")
        self.gpu_caches = kv_caches
        device = next(iter(kv_caches.values())).device
        low_priority, _ = torch.cuda.Stream.priority_range()
        self.load_stream = torch.cuda.Stream(device=device, priority=low_priority)

    def _blocks(self, prefill, start_token, token_count):
        keys = self.cache.keys(prefill.tokens[:token_count])
        layers = len(self.layer_names)
        for index in range(start_token // self.block_size, token_count // self.block_size):
            block_id = prefill.block_ids[index]
            if not 0 <= block_id < self._kv_cache_config.num_blocks:
                raise RuntimeError("Invalid GPU block ID")
            yield index, block_id, keys[index * layers:(index + 1) * layers]

    def _staging_buffer(self, size):
        if size <= 0 or size > self.capacity:
            raise ValueError("Pinned staging request is outside the configured capacity")
        if self.pinned_staging is None or self.pinned_staging.numel() < size:
            self.pinned_staging = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        return self.pinned_staging[:size]

    def _release_completed_loads(self, force=False):
        if not self.load_events:
            return
        if force:
            self.load_stream.synchronize()
        elif not all(event.query() for events in self.load_events for event in events.values()):
            return
        self.load_events.clear()
        self.active_staging.clear()

    @staticmethod
    def _block_runs(blocks):
        """Group adjacent scheduler block IDs so each run can use one copy."""
        if not blocks:
            return
        start = 0
        for index in range(1, len(blocks) + 1):
            if index == len(blocks) or blocks[index][1] != blocks[index - 1][1] + 1:
                yield start, index
                start = index

    def start_load_kv(self, forward_context, **kwargs):
        if not self.has_connector_metadata():
            return
        started_ns = time.perf_counter_ns()
        meta = self._get_connector_metadata()
        try:
            self._release_completed_loads()
            if meta.prefills:
                self.prefill_steps += 1
                self.prefill_requests += len(meta.prefills)
                self.max_prefills_per_step = max(
                    self.max_prefills_per_step, len(meta.prefills)
                )
                batch_size = len(meta.prefills)
                self.prefill_batch_sizes[batch_size] = (
                    self.prefill_batch_sizes.get(batch_size, 0) + 1
                )
            for prefill in meta.prefills:
                self.gpu_prefix_tokens += prefill.local_tokens
                if prefill.load_tokens == 0:
                    continue
                external_end = prefill.local_tokens + prefill.load_tokens
                block_bytes = (len(self.layer_names) * 2 * self.cache.config.num_kv_heads
                               * self.cache.config.head_dim * self.block_size * 2)
                num_blocks = prefill.load_tokens // self.block_size
                staging = torch.empty(num_blocks * block_bytes, dtype=torch.uint8, pin_memory=True)
                self.active_staging.append(staging)
                phase_started_ns = time.perf_counter_ns()
                keys = self.cache.group_keys(prefill.tokens[:external_end])
                first_block = prefill.local_tokens // self.block_size
                blocks = []
                for index in range(first_block, external_end // self.block_size):
                    block_id = prefill.block_ids[index]
                    if not 0 <= block_id < self._kv_cache_config.num_blocks:
                        raise RuntimeError("Invalid GPU block ID")
                    blocks.append((index, block_id, keys[index]))
                self.load_phase_ns["key_build"] += time.perf_counter_ns() - phase_started_ns
                layer_bytes = (2 * self.cache.config.num_kv_heads
                               * self.cache.config.head_dim * self.block_size * 2)
                restore_keys = [block_key for _, _, block_key in blocks]

                phase_started_ns = time.perf_counter_ns()
                copied = self.cache.copy_groups_to(restore_keys, staging, layer_bytes)
                self.load_phase_ns["host_copy"] += time.perf_counter_ns() - phase_started_ns
                self.restored_bytes += sum(copied)

                events = {}
                h2d_start = torch.cuda.Event(enable_timing=True)
                h2d_end = torch.cuda.Event(enable_timing=True)
                phase_started_ns = time.perf_counter_ns()
                with torch.cuda.stream(self.load_stream):
                    h2d_start.record(self.load_stream)
                    for layer_index, name in enumerate(self.layer_names):
                        for run_start, run_end in self._block_runs(blocks):
                            first_block = blocks[run_start][1]
                            last_block = blocks[run_end - 1][1] + 1
                            target = self.gpu_caches[name][first_block:last_block]
                            start = (layer_index * num_blocks + run_start) * layer_bytes
                            run_bytes = (run_end - run_start) * layer_bytes
                            if self.verify_restores:
                                target.fill_(float("nan"))
                            source = staging[start:start + run_bytes].view(torch.float16)
                            target.copy_(source.reshape(target.shape), non_blocking=True)
                        event = torch.cuda.Event()
                        event.record(self.load_stream)
                        events[name] = event
                    h2d_end.record(self.load_stream)
                self.load_phase_ns["h2d_enqueue"] += time.perf_counter_ns() - phase_started_ns
                self.load_events.append(events)
                self.load_device_events.append((h2d_start, h2d_end))

                if self.verify_restores:
                    self.load_stream.synchronize()
                    for layer_index, name in enumerate(self.layer_names):
                        for run_start, run_end in self._block_runs(blocks):
                            start = (layer_index * num_blocks + run_start) * layer_bytes
                            run_bytes = (run_end - run_start) * layer_bytes
                            expected = bytes(staging[start:start + run_bytes])
                            first_block = blocks[run_start][1]
                            last_block = blocks[run_end - 1][1] + 1
                            actual = (self.gpu_caches[name][first_block:last_block]
                                      .cpu().contiguous().numpy().tobytes())
                            if actual != expected:
                                raise RuntimeError("Restored KV bytes differ from HostStore")
                            self.verified_bytes += run_bytes
        finally:
            self.load_wall_ns += time.perf_counter_ns() - started_ns

    def wait_for_layer_load(self, layer_name):
        device = self.gpu_caches[layer_name].device
        current = torch.cuda.current_stream(device)
        for events in self.load_events:
            event = events.get(layer_name)
            if event is not None:
                current.wait_event(event)

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass  # Save complete blocks after forward, using registered tensor views.

    def wait_for_save(self):
        if not self.has_connector_metadata():
            return
        started_ns = time.perf_counter_ns()
        try:
            for prefill in self._get_connector_metadata().prefills:
                config = self.cache.config
                block_bytes = (len(self.layer_names) * 2 * config.num_kv_heads
                               * config.head_dim * self.block_size * 2)
                if block_bytes > self.capacity:
                    continue  # A block is cacheable only if every layer fits.
                blocks = [
                    (index, block_id, keys)
                    for index, block_id, keys in self._blocks(prefill, 0,
                                                               len(prefill.tokens))
                    if not self.cache.store.contains_group(keys[0], len(self.layer_names))
                ]
                blocks_per_batch = self.capacity // block_bytes
                if blocks and blocks_per_batch == 0:
                    continue
                for batch_start in range(0, len(blocks), blocks_per_batch):
                    batch = blocks[batch_start:batch_start + blocks_per_batch]
                    staging = self._staging_buffer(len(batch) * block_bytes)
                    payload_offsets = {}
                    layer_bytes = None
                    for layer_index, name in enumerate(self.layer_names):
                        for block_offset, (index, block_id, keys) in enumerate(batch):
                            source = self.gpu_caches[name][block_id]
                            payload_bytes = source.numel() * source.element_size()
                            if layer_bytes is None:
                                layer_bytes = payload_bytes
                            elif layer_bytes != payload_bytes:
                                raise RuntimeError("KV layers have different payload sizes")
                            offset = (layer_index * len(batch) + block_offset) * payload_bytes
                            target = staging[offset:offset + payload_bytes].view(torch.float16)
                            target.copy_(source.reshape(-1), non_blocking=True)
                            payload_offsets.setdefault(index, [None] * len(keys))[
                                layer_index
                            ] = offset
                    torch.cuda.synchronize(next(iter(self.gpu_caches.values())).device)
                    self._release_completed_loads(force=True)
                    prefixes = [prefill.tokens[:(index + 1) * self.block_size]
                                for index, _, _ in batch]
                    keys = [key for _, _, block_keys in batch for key in block_keys]
                    offsets = [payload_offsets[index][layer_index]
                               for index, _, block_keys in batch
                               for layer_index, _ in enumerate(block_keys)]
                    self.cache.put_many(prefixes, keys, staging, offsets,
                                        layer_bytes, len(self.layer_names))
                    self.saved_bytes += len(keys) * layer_bytes
        finally:
            self.save_wall_ns += time.perf_counter_ns() - started_ns

    def build_connector_worker_meta(self):
        return WorkerMetadata(self.cache.inventory())

    def snapshot(self):
        """Read-only diagnostics, callable through vLLM's collective RPC."""
        for start, end in self.load_device_events:
            end.synchronize()
            self.load_phase_ns["h2d_device"] += int(start.elapsed_time(end) * 1_000_000)
        self.load_device_events.clear()
        return {
            "saved_bytes": self.saved_bytes,
            "restored_bytes": self.restored_bytes,
            "verified_bytes": self.verified_bytes,
            "gpu_prefix_tokens": self.gpu_prefix_tokens,
            "prefill_requests": self.prefill_requests,
            "prefill_steps": self.prefill_steps,
            "max_prefills_per_step": self.max_prefills_per_step,
            "prefill_batch_sizes": dict(self.prefill_batch_sizes),
            "load_wall_ns": self.load_wall_ns,
            "load_phase_ns": dict(self.load_phase_ns),
            "save_wall_ns": self.save_wall_ns,
            "resident_blocks": len(self.cache.inventory()),
            "bytes_used": self.cache.store.bytes_used,
            "capacity_bytes": self.capacity,
            "store": self.cache.store.stats(),
            "layout": self.layout,
        }
