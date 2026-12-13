"""Compare no-connector inference with host reuse and eviction on a real GPU."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from kvdepot_vllm.runtime import engine_config, prepare_runtime


def prompts(tokenizer):
    # Explicit token inputs preserve exact block boundaries across requests.
    tokens = tokenizer.encode(
        "The library keeps reusable attention keys and values in host memory. " * 12,
        add_special_tokens=False,
    )[:53]
    replacement = tokenizer.encode("unrelated", add_special_tokens=False)[0]
    if len(tokens) != 53 or replacement in (tokens[0], tokens[32]):
        raise RuntimeError("Test prompt does not satisfy the required token boundaries")
    shared = tokens[:32] + [replacement] + tokens[33:]
    miss = [replacement] + tokens[1:]
    return [
        ("cold", tokens),
        ("repeat", tokens),
        ("partial_seed", tokens[:17]),
        ("gpu_plus_host", tokens),
        ("host_fallback", tokens),
        ("shared", shared),
        ("aligned", tokens[:48]),
        ("miss", miss),
    ]


def run_engine(model, mode, output):
    prepare_runtime()
    import torch
    from vllm import LLM, SamplingParams

    config = engine_config(model)
    if mode != "baseline":
        config["worker_extension_cls"] = "kvdepot_vllm.runtime.DiagnosticsWorkerExtension"
        hf = json.loads((model / "config.json").read_text())
        head_dim = hf["hidden_size"] // hf["num_attention_heads"]
        block_bytes = 2 * hf["num_hidden_layers"] * hf["num_key_value_heads"] * head_dim * 16 * 2
        config["kv_transfer_config"] = {
            "kv_connector": "KvDepotConnector",
            "kv_connector_module_path": "kvdepot_vllm.connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "capacity_bytes": 2 * block_bytes if mode == "eviction" else 64 * 1024 * 1024,
                "verify_restores": True,
            },
        }
    llm = LLM(**config)
    sampling = SamplingParams(temperature=0, max_tokens=12, seed=0)
    results = []
    for name, tokens in prompts(llm.get_tokenizer()):
        if name in {"partial_seed", "host_fallback", "shared"}:
            if not llm.reset_prefix_cache(reset_running_requests=False, reset_connector=False):
                raise RuntimeError("Could not reset the GPU prefix cache while preserving HostStore")
        before = llm.collective_rpc("kvdepot_snapshot")[0] if mode != "baseline" else None
        request = llm.generate([{"prompt_token_ids": tokens}], sampling, use_tqdm=False)[0]
        after = llm.collective_rpc("kvdepot_snapshot")[0] if mode != "baseline" else None
        generated = list(request.outputs[0].token_ids)
        if not generated:
            raise RuntimeError(f"Empty generation for {name}")
        results.append({
            "name": name, "prompt_token_ids": tokens, "output_token_ids": generated,
            "before": before, "after": after,
        })
    report = {
        "mode": mode, "vllm": importlib.metadata.version("vllm"),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "config": config, "requests": results,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")


def validate_reports(reports):
    baseline = reports["baseline"]["requests"]
    summaries = []
    expected_gpu_tokens = {
        "cold": 0, "repeat": 48, "partial_seed": 0, "gpu_plus_host": 16,
        "host_fallback": 0, "shared": 0, "aligned": 32, "miss": 0,
    }
    expected_host_tokens = {
        "cold": 0, "repeat": 0, "partial_seed": 16, "gpu_plus_host": 32,
        "host_fallback": 48, "shared": 32, "aligned": 0, "miss": 0,
    }
    expected_eviction_host_tokens = {
        "cold": 0, "repeat": 0, "partial_seed": 16, "gpu_plus_host": 0,
        "host_fallback": 32, "shared": 0, "aligned": 0, "miss": 0,
    }
    for mode in ("connector", "eviction"):
        for reference, actual in zip(baseline, reports[mode]["requests"], strict=True):
            if (reference["prompt_token_ids"] != actual["prompt_token_ids"]
                    or reference["output_token_ids"] != actual["output_token_ids"]):
                raise RuntimeError(f"Token mismatch for {mode}/{actual['name']}")
            before, after = actual["before"], actual["after"]
            saved = after["saved_bytes"] - before["saved_bytes"]
            restored = after["restored_bytes"] - before["restored_bytes"]
            verified = after["verified_bytes"] - before["verified_bytes"]
            # Logical per-layer [B,H,N,2D] FP16 layout.
            bytes_per_token = sum(layer["shape"][1] * layer["shape"][3] * 2
                                  for layer in after["layout"].values())
            expected_host = (
                expected_host_tokens[actual["name"]]
                if mode == "connector"
                else expected_eviction_host_tokens[actual["name"]]
            )
            gpu_tokens = after["gpu_prefix_tokens"] - before["gpu_prefix_tokens"]
            expected_gpu = expected_gpu_tokens[actual["name"]]
            if (restored != expected_host * bytes_per_token or verified != restored
                    or gpu_tokens != expected_gpu):
                raise RuntimeError(f"Unexpected restored bytes for {mode}/{actual['name']}")
            if after["bytes_used"] > after["capacity_bytes"]:
                raise RuntimeError("Host capacity exceeded")
            if actual["name"] == "cold" and saved == 0:
                raise RuntimeError("Cold request did not populate HostStore")
            summaries.append({
                "mode": mode, "request": actual["name"], "saved_bytes": saved,
                "restored_bytes": restored, "gpu_cached_tokens": gpu_tokens,
                "host_reused_tokens": expected_host,
                "tokens_equal": True,
            })
    if reports["eviction"]["requests"][-1]["after"]["store"]["evictions"] == 0:
        raise RuntimeError("Eviction scenario did not evict anything")
    return {"validation": "passed", "scenarios": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("build/vllm/integration"))
    parser.add_argument("--run", choices=("baseline", "connector", "eviction"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    model = args.model.resolve()
    if not (model / "config.json").is_file():
        parser.error("--model must contain a local config.json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.run:
        run_engine(model, args.run, args.output_dir / f"{args.run}.json")
        return
    summary_path = args.output_dir / "summary.json"
    # A failed rerun must not leave a previous success report looking current.
    summary_path.write_text(json.dumps({"validation": "running"}) + "\n")
    reports = {}
    for mode in ("baseline", "connector", "eviction"):
        # Each engine exits before the next starts, releasing all GPU state.
        log_path = args.output_dir / f"{mode}.log"
        print(f"Running {mode}; log: {log_path}", flush=True)
        with log_path.open("w") as log:
            result = subprocess.run([
                sys.executable, str(Path(__file__).resolve()), "--model", str(model),
                "--output-dir", str(args.output_dir.resolve()), "--run", mode,
            ], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            summary_path.write_text(json.dumps({"validation": "failed", "mode": mode}) + "\n")
            raise RuntimeError(f"{mode} failed; see {log_path}")
        reports[mode] = json.loads((args.output_dir / f"{mode}.json").read_text())
    summary = validate_reports(reports)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
