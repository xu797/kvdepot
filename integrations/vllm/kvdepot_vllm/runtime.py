"""Shared, reproducible settings for local integration experiments."""

import importlib.metadata
import os
from pathlib import Path


def prepare_runtime():
    if importlib.metadata.version("vllm") != "0.35.0":
        raise RuntimeError("This integration requires vLLM 0.35.0")
    cache = Path(".cache/vllm-integration").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    for variable, directory in {
        "VLLM_CACHE_ROOT": "vllm",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "TRITON_CACHE_DIR": "triton",
        "CUDA_CACHE_PATH": "cuda",
        "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    }.items():
        os.environ.setdefault(variable, str(cache / directory))
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"


def engine_config(model, max_num_seqs=1):
    return {
        "model": str(model),
        "dtype": "float16",
        "max_model_len": 512,
        "max_num_seqs": max_num_seqs,
        "gpu_memory_utilization": 0.35,
        "enforce_eager": True,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": False,
        "async_scheduling": False,
        "disable_hybrid_kv_cache_manager": True,
        "tensor_parallel_size": 1,
        "block_size": 16,
        "attention_config": {"backend": "FLASH_ATTN"},
        "seed": 0,
    }


class DiagnosticsWorkerExtension:
    """Named worker RPC; does not require serializing executable callables."""

    def kvdepot_snapshot(self):
        from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group

        return get_kv_transfer_group().snapshot()
