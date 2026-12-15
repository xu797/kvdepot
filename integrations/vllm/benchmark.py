"""Measure controlled vLLM GPU/host cache paths on one local GPU."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from kvdepot_vllm.runtime import engine_config, prepare_runtime


def prompt_tokens(tokenizer, target_tokens):
    text = "The library keeps reusable attention keys and values in host memory. "
    phrase_tokens = tokenizer.encode(text, add_special_tokens=False)
    repeats = (target_tokens + len(phrase_tokens) - 1) // len(phrase_tokens) + 2
    tokens = tokenizer.encode(text * repeats, add_special_tokens=False)
    while len(tokens) < target_tokens:
        repeats += max(1, target_tokens // len(phrase_tokens) // 10)
        tokens = tokenizer.encode(text * repeats, add_special_tokens=False)
    tokens = tokens[:target_tokens]
    if len(tokens) != target_tokens:
        raise RuntimeError(f"Could not construct a {target_tokens}-token prompt")
    return tokens


def summarize(samples):
    if not samples:
        return None
    ordered = sorted(samples)
    p90 = ordered[min(len(ordered) - 1, (9 * len(ordered) + 9) // 10 - 1)]
    return {
        "count": len(samples),
        "min_ms": min(samples),
        "median_ms": statistics.median(samples),
        "p90_ms": p90,
        "max_ms": max(samples),
        "mean_ms": statistics.fmean(samples),
    }


def snapshot(llm):
    return llm.collective_rpc("kvdepot_snapshot")[0]


def timed_request(llm, tokens, sampling):
    started_ns = time.perf_counter_ns()
    result = llm.generate([{"prompt_token_ids": tokens}], sampling, use_tqdm=False)[0]
    elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    if not result.outputs[0].token_ids:
        raise RuntimeError("Benchmark request generated no output tokens")
    metrics = result.metrics
    first_token_ms = None if metrics is None else metrics.first_token_latency * 1000.0
    return elapsed_ms, first_token_ms


def run_baseline(model, repeats, target_tokens):
    prepare_runtime()
    import torch
    from vllm import LLM, SamplingParams

    config = engine_config(model)
    config["max_model_len"] = max(config["max_model_len"], target_tokens + 1)
    config["enable_prefix_caching"] = False
    llm = LLM(**config)
    tokens = prompt_tokens(llm.get_tokenizer(), target_tokens)
    sampling = SamplingParams(temperature=0.0, max_tokens=1, seed=0)
    timed_request(llm, tokens, sampling)  # warm model/runtime, outside samples
    measured = [timed_request(llm, tokens, sampling) for _ in range(repeats)]
    samples = [elapsed for elapsed, _ in measured]
    ttft_samples = [ttft for _, ttft in measured if ttft is not None]
    return {
        "mode": "cold_recompute",
        "latency": summarize(samples),
        "vllm_ttft_metrics": summarize(ttft_samples),
        "one_token_request_wall_time": summarize(samples),
        "samples_ms": samples,
        "prompt_tokens": len(tokens),
        "max_output_tokens": 1,
        "gpu": torch.cuda.get_device_name(0),
    }


def run_connector(model, repeats, target_tokens, verify_restores):
    prepare_runtime()
    import torch
    from vllm import LLM, SamplingParams

    config = engine_config(model)
    config["max_model_len"] = max(config["max_model_len"], target_tokens + 1)
    config["worker_extension_cls"] = "kvdepot_vllm.runtime.DiagnosticsWorkerExtension"
    hf = json.loads((model / "config.json").read_text())
    head_dim = hf["hidden_size"] // hf["num_attention_heads"]
    block_bytes = 2 * hf["num_hidden_layers"] * hf["num_key_value_heads"] * head_dim * 16 * 2
    config["kv_transfer_config"] = {
        "kv_connector": "KvDepotConnector",
        "kv_connector_module_path": "kvdepot_vllm.connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "capacity_bytes": 64 * 1024 * 1024,
            "verify_restores": verify_restores,
        },
    }
    llm = LLM(**config)
    tokens = prompt_tokens(llm.get_tokenizer(), target_tokens)
    cacheable_tokens = ((len(tokens) - 1) // 16) * 16
    sampling = SamplingParams(temperature=0.0, max_tokens=1, seed=0)
    population_before = snapshot(llm)
    population_ms, _ = timed_request(llm, tokens, sampling)
    population_after = snapshot(llm)
    population = {
        "one_token_request_wall_ms": population_ms,
        "saved_bytes": population_after["saved_bytes"] - population_before["saved_bytes"],
        "connector_save_wall_ms": (
            population_after["save_wall_ns"] - population_before["save_wall_ns"]
        ) / 1_000_000.0,
    }

    results = []

    def collect(name, prepare, expected_gpu, expected_host):
        samples = []
        ttft_samples = []
        gpu_tokens = 0
        host_bytes = 0
        verified_bytes = 0
        load_ns = 0
        phase_ns = {}
        for _ in range(repeats):
            prepare()
            before = snapshot(llm)
            elapsed, ttft = timed_request(llm, tokens, sampling)
            samples.append(elapsed)
            if ttft is not None:
                ttft_samples.append(ttft)
            after = snapshot(llm)
            gpu_tokens += after["gpu_prefix_tokens"] - before["gpu_prefix_tokens"]
            host_bytes += after["restored_bytes"] - before["restored_bytes"]
            verified_bytes += after["verified_bytes"] - before["verified_bytes"]
            load_ns += after["load_wall_ns"] - before["load_wall_ns"]
            for phase, value in after["load_phase_ns"].items():
                phase_ns[phase] = phase_ns.get(phase, 0) + value - before["load_phase_ns"][phase]
        if gpu_tokens != expected_gpu:
            raise RuntimeError(f"{name}: expected {expected_gpu} GPU tokens, got {gpu_tokens}")
        bytes_per_token = (2 * hf["num_hidden_layers"] * hf["num_key_value_heads"]
                           * head_dim * 2)
        if host_bytes != expected_host * bytes_per_token * repeats:
            raise RuntimeError(f"{name}: unexpected host bytes {host_bytes}")
        if verify_restores and verified_bytes != expected_host * bytes_per_token * repeats:
            raise RuntimeError(f"{name}: unexpected verified bytes {verified_bytes}")
        results.append({
            "mode": name,
            "latency": summarize(samples),
            "vllm_ttft_metrics": summarize(ttft_samples),
            "one_token_request_wall_time": summarize(samples),
            "samples_ms": samples,
            "gpu_cached_tokens": gpu_tokens,
            "host_restored_bytes": host_bytes,
            "verified_bytes": verified_bytes,
            "load_prepare_enqueue_wall_ms": load_ns / 1_000_000.0,
            "load_phases_ms": {
                phase: value / 1_000_000.0 for phase, value in phase_ns.items()
            },
        })

    collect("gpu_hit", lambda: None, cacheable_tokens * repeats, 0)

    def host_prepare():
        if not llm.reset_prefix_cache(reset_running_requests=False, reset_connector=False):
            raise RuntimeError("Could not clear GPU cache while preserving host cache")

    collect("host_hit", host_prepare, 0, cacheable_tokens)

    def combined_prepare():
        host_prepare()
        partial = tokens[:17]
        timed_request(llm, partial, sampling)

    collect("gpu_plus_host", combined_prepare, 16 * repeats, cacheable_tokens - 16)
    return {
        "mode": "layered_connector",
        "gpu": torch.cuda.get_device_name(0),
        "prompt_tokens": len(tokens),
        "cacheable_prefix_tokens": cacheable_tokens,
        "max_output_tokens": 1,
        "verify_restores": verify_restores,
        "block_bytes": block_bytes,
        "population": population,
        "scenarios": results,
    }


def run_child(model, mode, repeats, target_tokens, verify_restores, output):
    report = (run_baseline(model, repeats, target_tokens) if mode == "baseline"
              else run_connector(model, repeats, target_tokens, verify_restores))
    report["vllm"] = importlib.metadata.version("vllm")
    output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=int, default=53)
    parser.add_argument("--verify-restores", action="store_true",
                        help="Compare every restored Host KV byte on the GPU; not for timing")
    parser.add_argument("--output-dir", type=Path, default=Path("build/vllm/benchmark"))
    parser.add_argument("--run", choices=("baseline", "connector"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    if args.prompt_tokens < 33:
        parser.error("--prompt-tokens must be at least 33")
    model = args.model.resolve()
    if not (model / "config.json").is_file():
        parser.error("--model must contain a local config.json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.run:
        run_child(model, args.run, args.repeats, args.prompt_tokens, args.verify_restores,
                  args.output_dir / f"{args.run}.json")
        return
    reports = {}
    for mode in ("baseline", "connector"):
        log = args.output_dir / f"{mode}.log"
        print(f"Running {mode}; log: {log}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run([
                sys.executable, str(Path(__file__).resolve()), "--model", str(model),
                "--repeats", str(args.repeats), "--prompt-tokens", str(args.prompt_tokens), "--output-dir",
                str(args.output_dir.resolve()), "--run", mode,
                *(["--verify-restores"] if args.verify_restores else []),
            ], stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{mode} failed; see {log}")
        reports[mode] = json.loads((args.output_dir / f"{mode}.json").read_text())
    report = {
        "validation": "passed",
        "performance_measurement": not args.verify_restores,
        "measurement": "llm.generate wall time; engine startup and cache resets excluded",
        "baseline": reports["baseline"],
        "connector": reports["connector"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
