#!/usr/bin/env python
"""
Single-node vLLM baseline benchmark for Ray Data LLM batch inference.

Measures throughput and supports env-driven thresholds and
JSON artifact output.
"""
import json
import os
import sys

import pytest

import ray
from ray.llm._internal.batch.benchmark.dataset import ShareGPTDataset
from ray.llm._internal.batch.benchmark.benchmark_processor import (
    Mode,
    VLLM_SAMPLING_PARAMS,
    benchmark,
)


# Benchmark constants
NUM_REQUESTS = 1000
MODEL_ID = "facebook/opt-1.3b"
BATCH_SIZE = 64
CONCURRENCY = 1


@pytest.fixture(autouse=True)
def disable_vllm_compile_cache(monkeypatch):
    """Disable vLLM compile cache to avoid cache corruption."""
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")


@pytest.fixture(autouse=True)
def cleanup_ray_resources():
    """Cleanup Ray resources between tests."""
    yield
    ray.shutdown()


def _get_float_env(name: str, default: float | None = None) -> float | None:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        raise AssertionError(f"Invalid float for {name}: {value}")


def test_single_node_baseline_benchmark():
    """
    Single-node baseline benchmark: facebook/opt-1.3b, TP=1, PP=1, 1000 prompts.

    Logs BENCHMARK_* metrics and optionally asserts perf thresholds from env:
    - RAY_DATA_LLM_BENCHMARK_MIN_THROUGHPUT (req/s)
    - RAY_DATA_LLM_BENCHMARK_MAX_LATENCY_S (seconds)
    Writes JSON artifact to RAY_LLM_BENCHMARK_ARTIFACT_PATH if set.
    """
    # Dataset setup
    dataset_path = os.getenv(
        "RAY_LLM_BENCHMARK_DATASET_PATH", "/tmp/ray_llm_benchmark_dataset"
    )

    dataset = ShareGPTDataset(
        dataset_path=dataset_path,
        seed=0,
        hf_dataset_id="Crystalcareai/Code-feedback-sharegpt-renamed",
        hf_split="train",
        truncate_prompt=2048,
    )

    print(f"Loading {NUM_REQUESTS} prompts from ShareGPT dataset...")
    prompts = dataset.sample(num_requests=NUM_REQUESTS)
    print(f"Loaded {len(prompts)} prompts")

    ds = ray.data.from_items(prompts)

    # Benchmark config (single node, TP=1, PP=1)
    print(
        f"\nBenchmark: {MODEL_ID}, batch={BATCH_SIZE}, concurrency={CONCURRENCY}, TP=1, PP=1"
    )

    # Use benchmark processor to run a single-node vLLM benchmark
    result = benchmark(
        Mode.VLLM_ENGINE,
        ds,
        batch_size=BATCH_SIZE,
        concurrency=CONCURRENCY,
        model=MODEL_ID,
        sampling_params=VLLM_SAMPLING_PARAMS,
        pipeline_parallel_size=1,
        tensor_parallel_size=1,
    )

    result.show()

    # Assertions and metrics
    assert result.samples == len(prompts)
    assert result.throughput > 0

    print("\n" + "=" * 60)
    print("BENCHMARK METRICS")
    print("=" * 60)
    print(f"BENCHMARK_THROUGHPUT: {result.throughput:.4f} req/s")
    print(f"BENCHMARK_LATENCY: {result.elapsed_s:.4f} s")
    print(f"BENCHMARK_SAMPLES: {result.samples}")
    # vLLM engine profile metrics
    if result.avg_ttft_ms > 0:
        print(f"BENCHMARK_VLLM_AVG_TTFT_MS: {result.avg_ttft_ms:.2f}")
        print(f"BENCHMARK_VLLM_P99_TTFT_MS: {result.p99_ttft_ms:.2f}")
    if result.avg_tpot_ms > 0:
        print(f"BENCHMARK_VLLM_AVG_TPOT_MS: {result.avg_tpot_ms:.2f}")
        print(f"BENCHMARK_VLLM_P99_TPOT_MS: {result.p99_tpot_ms:.2f}")
    if result.avg_e2e_latency_ms > 0:
        print(f"BENCHMARK_VLLM_AVG_E2E_LATENCY_MS: {result.avg_e2e_latency_ms:.2f}")
    if result.token_throughput > 0:
        print(f"BENCHMARK_VLLM_TOKEN_THROUGHPUT: {result.token_throughput:.2f} tok/s")
    if result.vllm_engine_time_ratio > 0:
        print(f"BENCHMARK_VLLM_ENGINE_TIME_RATIO: {result.vllm_engine_time_ratio:.3f}")
    print("=" * 60)

    # Optional thresholds to fail on regressions
    min_throughput = _get_float_env("RAY_DATA_LLM_BENCHMARK_MIN_THROUGHPUT", 5)
    max_latency_s = _get_float_env("RAY_DATA_LLM_BENCHMARK_MAX_LATENCY_S", 150)
    max_ttft_ms = _get_float_env("RAY_DATA_LLM_BENCHMARK_MAX_TTFT_MS")
    max_tpot_ms = _get_float_env("RAY_DATA_LLM_BENCHMARK_MAX_TPOT_MS")
    min_token_throughput = _get_float_env("RAY_DATA_LLM_BENCHMARK_MIN_TOKEN_THROUGHPUT")
    if min_throughput is not None:
        assert (
            result.throughput >= min_throughput
        ), f"Throughput regression: {result.throughput:.4f} < {min_throughput:.4f} req/s"
    if max_latency_s is not None:
        assert (
            result.elapsed_s <= max_latency_s
        ), f"Latency regression: {result.elapsed_s:.4f} > {max_latency_s:.4f} s"
    if max_ttft_ms is not None and result.avg_ttft_ms > 0:
        assert (
            result.avg_ttft_ms <= max_ttft_ms
        ), f"TTFT regression: {result.avg_ttft_ms:.2f} > {max_ttft_ms:.2f} ms"
    if max_tpot_ms is not None and result.avg_tpot_ms > 0:
        assert (
            result.avg_tpot_ms <= max_tpot_ms
        ), f"TPOT regression: {result.avg_tpot_ms:.2f} > {max_tpot_ms:.2f} ms"
    if min_token_throughput is not None and result.token_throughput > 0:
        assert (
            result.token_throughput >= min_token_throughput
        ), f"Token throughput regression: {result.token_throughput:.2f} < {min_token_throughput:.2f} tok/s"

    # Optional JSON artifact emission for downstream ingestion
    artifact_path = os.getenv("RAY_LLM_BENCHMARK_ARTIFACT_PATH")
    if artifact_path:
        metrics = {
            "model": MODEL_ID,
            "batch_size": BATCH_SIZE,
            "concurrency": CONCURRENCY,
            "samples": int(result.samples),
            "throughput_req_per_s": float(result.throughput),
            "elapsed_s": float(result.elapsed_s),
            "vllm_engine_metrics": {
                "avg_ttft_ms": float(result.avg_ttft_ms),
                "p50_ttft_ms": float(result.p50_ttft_ms),
                "p99_ttft_ms": float(result.p99_ttft_ms),
                "avg_tpot_ms": float(result.avg_tpot_ms),
                "p50_tpot_ms": float(result.p50_tpot_ms),
                "p99_tpot_ms": float(result.p99_tpot_ms),
                "avg_e2e_latency_ms": float(result.avg_e2e_latency_ms),
                "p50_e2e_latency_ms": float(result.p50_e2e_latency_ms),
                "p99_e2e_latency_ms": float(result.p99_e2e_latency_ms),
                "avg_input_tokens": float(result.avg_input_tokens),
                "avg_output_tokens": float(result.avg_output_tokens),
                "token_throughput": float(result.token_throughput),
                "vllm_engine_time_ratio": float(result.vllm_engine_time_ratio),
            },
        }
        try:
            os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
            with open(artifact_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, sort_keys=True)
            print(f"Wrote benchmark artifact to: {artifact_path}")
        except Exception as e:  # noqa: BLE001
            print(
                f"Warning: failed to write benchmark artifact to {artifact_path}: {e}"
            )


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", "-s", __file__]))
