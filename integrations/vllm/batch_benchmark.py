"""Compare cold, native GPU, connector GPU and HostStore batch reuse."""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmark import prompt_tokens, summarize
from kvdepot_vllm.runtime import engine_config, prepare_runtime


def make_prompts(tokenizer, length, batch_size, shared_prefix_tokens=0):
    """Give each batch member a distinct cacheable suffix."""
    shared = prompt_tokens(tokenizer, shared_prefix_tokens) if shared_prefix_tokens else []
    prompts = []
    for index in range(batch_size):
        phrase = tokenizer.encode(
            f"Batch member {index} uses an independent suffix. ", add_special_tokens=False,
        )
        if not phrase:
            raise ValueError("Tokenizer returned an empty batch marker")
        suffix_length = length - len(shared)
        suffix = (phrase * math.ceil(suffix_length / len(phrase)))[:suffix_length]
        prompts.append(shared + suffix)
    cacheable = ((length - 1) // 16) * 16
    if len({tuple(tokens[:cacheable]) for tokens in prompts}) != batch_size:
        raise ValueError("Batch prompts must differ inside their cacheable prefixes")
    return prompts


def cache_geometry(model, prompts):
    """Budget every unique complete block saved by population requests."""
    hf = json.loads((model / "config.json").read_text())
    head_dim = hf.get("head_dim", hf["hidden_size"] // hf["num_attention_heads"])
    bytes_per_token = 2 * hf["num_hidden_layers"] * hf["num_key_value_heads"] * head_dim * 2
    prefixes = {tuple(tokens[:end]) for tokens in prompts
                for end in range(16, len(tokens) + 1, 16)}
    return bytes_per_token, len(prefixes) * 16 * bytes_per_token


def timed_batch(llm, prompts, sampling):
    started_ns = time.perf_counter_ns()
    outputs = llm.generate(
        [{"prompt_token_ids": tokens} for tokens in prompts], sampling, use_tqdm=False,
    )
    elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    if len(outputs) != len(prompts) or any(
        not item.outputs or not item.outputs[0].token_ids for item in outputs
    ):
        raise RuntimeError("Batched generation returned an incomplete result")
    ttft = [item.metrics.first_token_latency * 1000.0 for item in outputs
            if item.metrics is not None and item.metrics.first_token_latency is not None]
    return elapsed_ms, [list(item.outputs[0].token_ids) for item in outputs], ttft


def snapshot(llm):
    return llm.collective_rpc("kvdepot_snapshot")[0]


def check_counters(before, after, expected_gpu_tokens, expected_host_bytes, verify):
    expected = {"gpu_prefix_tokens": expected_gpu_tokens,
                "restored_bytes": expected_host_bytes, "saved_bytes": 0}
    if verify:
        expected["verified_bytes"] = expected_host_bytes
    for name, value in expected.items():
        actual = after[name] - before[name]
        if actual != value:
            raise RuntimeError(f"{name}: expected {value}, got {actual}")
    expected_requests = after.get("expected_prefill_requests")
    batch_size = after.get("expected_batch_size", 1)
    batch_distribution = {
        size: count - before["prefill_batch_sizes"].get(size, 0)
        for size, count in after["prefill_batch_sizes"].items()
    }
    batch_distribution = {size: count for size, count in batch_distribution.items() if count}
    observed_requests = sum(size * count for size, count in batch_distribution.items())
    if expected_requests is not None and (
        after["prefill_requests"] - before["prefill_requests"] != expected_requests
        or observed_requests != expected_requests
        or (batch_size > 1 and not any(size > 1 for size in batch_distribution))
    ):
        raise RuntimeError(
            "Unexpected prefill schedule: "
            f"requests={after['prefill_requests'] - before['prefill_requests']}/"
            f"{expected_requests}, observed batch sizes={batch_distribution}"
        )
    return batch_distribution
    if after["store"]["evictions"] != before["store"]["evictions"]:
        raise RuntimeError("HostStore eviction invalidated this full-hit benchmark")


def run_child(args):
    prepare_runtime()
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = make_prompts(tokenizer, args.prompt_tokens, args.batch_size,
                           args.shared_prefix_tokens)
    bytes_per_token, required_bytes = cache_geometry(args.model, prompts)
    capacity = (args.capacity_mib * 1024 * 1024 if args.capacity_mib is not None
                else required_bytes + 16 * bytes_per_token)
    if capacity < required_bytes:
        raise ValueError(f"HostStore needs at least {required_bytes} payload bytes")
    config = engine_config(args.model, max_num_seqs=args.batch_size)
    config["max_model_len"] = max(config["max_model_len"], args.prompt_tokens + 1)
    config["max_num_batched_tokens"] = max(2048, args.batch_size * (args.prompt_tokens + 1))
    if args.run == "connector":
        config["worker_extension_cls"] = "kvdepot_vllm.runtime.DiagnosticsWorkerExtension"
        config["kv_transfer_config"] = {
            "kv_connector": "KvDepotConnector",
            "kv_connector_module_path": "kvdepot_vllm.connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "capacity_bytes": capacity, "verify_restores": args.verify_restores,
            },
        }
    elif args.run == "baseline":
        config["enable_prefix_caching"] = False

    llm = LLM(**config)
    sampling = SamplingParams(temperature=0.0, max_tokens=1, seed=0)
    population_before = snapshot(llm) if args.run == "connector" else None
    population_ms, expected_output, _ = timed_batch(llm, prompts, sampling)
    population_after = snapshot(llm) if args.run == "connector" else None
    if population_after is not None:
        saved = population_after["saved_bytes"] - population_before["saved_bytes"]
        if saved != required_bytes or population_after["bytes_used"] != required_bytes:
            raise RuntimeError(f"Population incomplete: expected {required_bytes} bytes, saved {saved}")

    cacheable = ((args.prompt_tokens - 1) // 16) * 16
    scenarios = []

    def collect(name, host=False):
        samples, ttft_samples = [], []
        before = snapshot(llm) if args.run == "connector" else None
        for _ in range(args.repeats):
            if host and not llm.reset_prefix_cache(
                reset_running_requests=False, reset_connector=False,
            ):
                raise RuntimeError("Could not clear GPU cache while preserving HostStore")
            elapsed, output, ttft = timed_batch(llm, prompts, sampling)
            if output != expected_output:
                raise RuntimeError(f"{name}: output differs from the population request")
            samples.append(elapsed)
            ttft_samples.extend(ttft)
        result = {
            "mode": name, "latency": summarize(samples), "samples_ms": samples,
            "vllm_ttft_metrics": summarize(ttft_samples),
            "requests_per_second": args.batch_size / (statistics.fmean(samples) / 1000.0),
            "output_token_ids": expected_output,
        }
        if before is not None:
            after = snapshot(llm)
            total_tokens = cacheable * args.batch_size * args.repeats
            host_bytes = total_tokens * bytes_per_token if host else 0
            after["expected_prefill_requests"] = args.batch_size * args.repeats
            after["expected_batch_size"] = args.batch_size
            batch_distribution = check_counters(
                before, after, 0 if host else total_tokens, host_bytes,
                args.verify_restores,
            )
            result.update({
                "gpu_cached_tokens": after["gpu_prefix_tokens"] - before["gpu_prefix_tokens"],
                "prefill_requests": after["prefill_requests"] - before["prefill_requests"],
                "prefill_steps": after["prefill_steps"] - before["prefill_steps"],
                "max_prefills_per_step": after["max_prefills_per_step"],
                "prefill_batch_sizes": batch_distribution,
                "host_restored_bytes": after["restored_bytes"] - before["restored_bytes"],
                "verified_bytes": after["verified_bytes"] - before["verified_bytes"],
                "load_prepare_enqueue_wall_ms": (after["load_wall_ns"] - before["load_wall_ns"]) / 1e6,
                "load_phases_ms": {
                    phase: (value - before["load_phase_ns"][phase]) / 1e6
                    for phase, value in after["load_phase_ns"].items()
                },
            })
        scenarios.append(result)

    if args.run == "connector":
        collect("connector_gpu_hit")
        collect("connector_host_hit", host=True)
    else:
        collect("cold_recompute" if args.run == "baseline" else "native_gpu_hit")
    return {
        "validation": "passed", "model": str(args.model), "engine_config": config,
        "batch_size": args.batch_size, "prompt_tokens": args.prompt_tokens,
        "shared_prefix_tokens": args.shared_prefix_tokens,
        "cacheable_tokens_per_request": cacheable,
        "host_required_bytes": required_bytes, "host_capacity_bytes": capacity,
        "population_wall_ms": population_ms,
        "population_saved_bytes": None if population_after is None else (
            population_after["saved_bytes"] - population_before["saved_bytes"]),
        "scenarios": scenarios, "verify_restores": args.verify_restores,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "vllm": importlib.metadata.version("vllm"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--shared-prefix-tokens", type=int, default=0)
    parser.add_argument("--capacity-mib", type=int, help="Default: enough for every unique block")
    parser.add_argument("--verify-restores", action="store_true", help="Slow GPU byte verification")
    parser.add_argument("--output-dir", type=Path, default=Path("build/vllm/batch-benchmark"))
    parser.add_argument("--run", choices=("baseline", "gpu", "connector"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeats < 2 or args.prompt_tokens < 33:
        parser.error("batch size must be positive, repeats at least 2, prompt at least 33")
    cacheable = ((args.prompt_tokens - 1) // 16) * 16
    if not 0 <= args.shared_prefix_tokens <= cacheable - 16:
        parser.error("shared prefix must leave at least one distinct cacheable block")
    if args.capacity_mib is not None and args.capacity_mib < 1:
        parser.error("--capacity-mib must be positive")
    args.model = args.model.resolve()
    if not (args.model / "config.json").is_file():
        parser.error("--model must contain a local config.json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.run:
        report = run_child(args)
        (args.output_dir / f"{args.run}.json").write_text(json.dumps(report, indent=2) + "\n")
        return

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps({"validation": "running"}) + "\n")
    reports = {}
    try:
        for mode in ("baseline", "gpu", "connector"):
            log = args.output_dir / f"{mode}.log"
            print(f"Running {mode}; log: {log}", flush=True)
            command = [sys.executable, str(Path(__file__).resolve()),
                       *sys.argv[1:], "--run", mode]
            with log.open("w") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{mode} failed; see {log}")
            reports[mode] = json.loads((args.output_dir / f"{mode}.json").read_text())
        expected = reports["baseline"]["scenarios"][0]["output_token_ids"]
        for report in reports.values():
            for scenario in report["scenarios"]:
                if scenario["output_token_ids"] != expected:
                    raise RuntimeError(f"{scenario['mode']}: output differs from cold baseline")
    except Exception as error:
        summary_path.write_text(json.dumps({"validation": "failed", "error": str(error)}) + "\n")
        raise
    report = {
        "validation": "passed", "performance_measurement": not args.verify_restores,
        "measurement": "One-token llm.generate batch wall time; startup, population, resets excluded",
        "overlap_verified": False,
        "baseline": reports["baseline"], "native_gpu": reports["gpu"],
        "connector": reports["connector"],
    }
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
