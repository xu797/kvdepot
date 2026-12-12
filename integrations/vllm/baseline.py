"""Validate the pinned vLLM environment with a local, deterministic model run."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local model snapshot directory")
    parser.add_argument("--output", type=Path, default=Path("build/vllm/baseline.json"))
    args = parser.parse_args()
    model = args.model.resolve()
    if not (model / "config.json").is_file():
        parser.error("--model must contain a local config.json")
    if importlib.metadata.version("vllm") != "0.35.0":
        raise RuntimeError("This integration environment requires vLLM 0.35.0")

    # Keep downloads disabled and runtime caches inside the workspace.
    cache = Path(".cache/vllm-integration").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("VLLM_CACHE_ROOT", str(cache / "vllm"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache / "torchinductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache / "triton"))
    os.environ.setdefault("CUDA_CACHE_PATH", str(cache / "cuda"))
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(cache / "flashinfer"))
    # Greedy validation does not need FlashInfer's sampling JIT toolchain.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    # The GPU preflight runs in the parent; workers need a fresh CUDA context.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A visible NVIDIA GPU is required; no CPU fallback is used")

    from vllm import LLM, SamplingParams

    config = {
        "model": str(model),
        "dtype": "float16",
        "max_model_len": 512,
        "max_num_seqs": 1,
        "gpu_memory_utilization": 0.35,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "tensor_parallel_size": 1,
        "attention_config": {"backend": "FLASH_ATTN"},
        "seed": 0,
    }
    llm = LLM(**config)
    tokenizer = llm.get_tokenizer()
    prompt = tokenizer.apply_chat_template(
        [{
            "role": "user",
            "content": (
                "Explain in two short sentences what a key-value cache does "
                "in transformer inference."
            ),
        }],
        tokenize=False,
        add_generation_prompt=True,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=24, seed=0)
    first = llm.generate([prompt], sampling, use_tqdm=False)[0]
    second = llm.generate([prompt], sampling, use_tqdm=False)[0]
    first_ids = list(first.outputs[0].token_ids)
    second_ids = list(second.outputs[0].token_ids)
    if not first_ids or first_ids != second_ids:
        raise RuntimeError("Repeated greedy generations did not produce identical token IDs")

    result = {
        "validation": "passed",
        "connector_enabled": False,
        "python": sys.version,
        "vllm": importlib.metadata.version("vllm"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "config": config,
        "environment": {
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        },
        "sampling": {"temperature": 0.0, "max_tokens": 24, "seed": 0},
        "prompt_token_ids": list(first.prompt_token_ids),
        "output_token_ids": first_ids,
        "repeat_output_token_ids": second_ids,
        "output_text": first.outputs[0].text,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
