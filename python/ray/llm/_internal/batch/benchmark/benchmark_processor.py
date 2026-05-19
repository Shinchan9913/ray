#!/usr/bin/env python
"""
Benchmark Ray Data LLM offline batch inference throughput.

Sample usage:
python ray.llm._internal.batch.benchmark.benchmark_processor --mode vllm_engine --batch-size 64 --concurrency 1 --num-prompts 10000 --model facebook/opt-1.3b
    --tensor-parallel-size 2 --pipeline-parallel-size 2 --distributed-executor-backend ray
"""

import argparse
import sys
import statistics
from dataclasses import dataclass
from enum import Enum
from time import perf_counter, sleep
from typing import List

import ray
from .dataset import ShareGPTDataset
from ray import data, serve
from ray.data.llm import (
    ChatTemplateStageConfig,
    DetokenizeStageConfig,
    ServeDeploymentProcessorConfig,
    TokenizerStageConfig,
    build_processor,
    vLLMEngineProcessorConfig,
)
from ray.serve.llm import (
    LLMConfig,
    ModelLoadingConfig,
    build_llm_deployment,
)
from ray.serve.llm.openai_api_models import CompletionRequest


class Mode(Enum):
    """Processor to benchmark."""

    VLLM_ENGINE = "vllm_engine"
    SHARED_VLLM_ENGINE = "shared_vllm_engine"
    SERVE_DEPLOYMENT = "serve_deployment"
    SHARED_SERVE_DEPLOYMENT = "shared_serve_deployment"
    CLASSIFY = "classify"


# Default sampling parameters -- ensure a fair comparison by omitting sampling-induced variance
VLLM_SAMPLING_PARAMS = {
    "top_p": 1.0,
    "temperature": 1.0,
    "max_tokens": 100,
    "ignore_eos": True,
}

# Default vLLM engine kwargs
VLLM_ENGINE_KWARGS = {
    "max_num_batched_tokens": 4096,
}

# Default tokenization kwargs for classification -- truncate to max_model_len.
CLASSIFY_TOKENIZATION_KWARGS_DEFAULT = {"truncation": True, "max_length": 512}


def build_vllm_engine_kwargs(**kwargs) -> dict:
    """Build vLLM engine kwargs from command line arguments."""
    engine_kwargs = VLLM_ENGINE_KWARGS.copy()
    engine_kwargs.update({k: v for k, v in kwargs.items() if v is not None})
    return engine_kwargs


def _build_vllm_engine_config(
    model: str,
    batch_size: int,
    concurrency: int,
    pipeline_parallel_size: int = None,
    tensor_parallel_size: int = None,
    distributed_executor_backend: str = None,
    task_type: str = None,
    max_model_len: int = None,
) -> vLLMEngineProcessorConfig:
    """Helper to create vLLMEngineProcessorConfig."""
    engine_kwargs = build_vllm_engine_kwargs(
        pipeline_parallel_size=pipeline_parallel_size,
        tensor_parallel_size=tensor_parallel_size,
        distributed_executor_backend=distributed_executor_backend,
    )
    if max_model_len is not None:
        engine_kwargs["max_model_len"] = max_model_len

    config = vLLMEngineProcessorConfig(
        model_source=model,
        batch_size=batch_size,
        concurrency=concurrency,
        apply_chat_template=False,
        tokenize=False,
        detokenize=False,
        engine_kwargs=engine_kwargs,
    )

    if task_type is not None:
        config.task_type = task_type

    return config


def _build_serve_deployment_config(
    batch_size: int,
    concurrency: int,
    deployment_name: str = None,
    app_name: str = None,
) -> ServeDeploymentProcessorConfig:
    """Helper to create ServeDeploymentProcessorConfig."""
    return ServeDeploymentProcessorConfig(
        deployment_name=deployment_name,
        app_name=app_name,
        dtype_mapping={
            "CompletionRequest": CompletionRequest,
        },
        batch_size=batch_size,
        concurrency=concurrency,
    )


@dataclass(slots=True)
class BenchmarkResult:
    mode: Mode
    batch_size: int
    concurrency: int
    samples: int
    elapsed_s: float
    # vLLM engine profile metrics (aggregated from per-request metrics)
    avg_ttft_ms: float = 0.0
    p50_ttft_ms: float = 0.0
    p99_ttft_ms: float = 0.0
    avg_tpot_ms: float = 0.0
    p50_tpot_ms: float = 0.0
    p99_tpot_ms: float = 0.0
    avg_e2e_latency_ms: float = 0.0
    p50_e2e_latency_ms: float = 0.0
    p99_e2e_latency_ms: float = 0.0
    avg_input_tokens: float = 0.0
    avg_output_tokens: float = 0.0
    token_throughput: float = 0.0
    vllm_engine_time_ratio: float = 0.0

    @property
    def throughput(self) -> float:
        return self.samples / self.elapsed_s if self.elapsed_s else 0.0

    def show(self) -> None:
        print("\n" + "=" * 60)
        print(f"BENCHMARK - {self.mode}")
        print("=" * 60)
        print(f"Samples     : {self.samples}")
        print(f"Batch size  : {self.batch_size}")
        print(f"Concurrency : {self.concurrency}")
        print(f"Time (s)    : {self.elapsed_s:.2f}")
        print(f"Throughput  : {self.throughput:.2f} req/s")
        print("=" * 60)

        # Print vLLM engine profile section if metrics were collected
        if self.avg_ttft_ms > 0 or self.avg_tpot_ms > 0:
            print()
            print("-" * 60)
            print("vLLM ENGINE PROFILE")
            print("-" * 60)
            print(f"TTFT (ms):              avg={self.avg_ttft_ms:<8.2f}  p50={self.p50_ttft_ms:<8.2f}  p99={self.p99_ttft_ms:<8.2f}")
            print(f"TPOT (ms):              avg={self.avg_tpot_ms:<8.2f}  p50={self.p50_tpot_ms:<8.2f}  p99={self.p99_tpot_ms:<8.2f}")
            print(f"E2E Latency (ms):       avg={self.avg_e2e_latency_ms:<8.2f}  p50={self.p50_e2e_latency_ms:<8.2f}  p99={self.p99_e2e_latency_ms:<8.2f}")
            print(f"Input tokens:           avg={self.avg_input_tokens:<8.1f}")
            print(f"Output tokens:          avg={self.avg_output_tokens:<8.1f}")
            print(f"Token throughput:       {self.token_throughput:<8.2f} tok/s")
            print(f"Engine time ratio:      {self.vllm_engine_time_ratio:<8.3f}  ({self.vllm_engine_time_ratio * 100:.1f}% vLLM, {(1 - self.vllm_engine_time_ratio) * 100:.1f}% Ray Data)")
            print("-" * 60)


def _percentile(values: List[float], p: float) -> float:
    """Compute the p-th percentile of a sorted list of values."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (p / 100.0) * (len(sorted_vals) - 1)
    f = int(k)
    c = k - f
    if f + 1 < len(sorted_vals):
        return sorted_vals[f] * (1 - c) + sorted_vals[f + 1] * c
    return sorted_vals[f]


def _compute_vllm_stats(
    output_rows: List[dict],
    total_elapsed_s: float,
) -> dict:
    """Aggregate vLLM per-request metrics from output rows.

    Args:
        output_rows: List of output dicts from the vLLM engine stage.
            Each row may contain a ``metrics`` dict with vLLM
            ``RequestOutput.metrics`` fields (TTFT, TPOT, E2E latency,
            etc.) and a ``time_taken_llm`` field.
        total_elapsed_s: Total wall-clock time of the benchmark run.

    Returns:
        A dict of aggregated vLLM engine profile metrics suitable for
        constructing a ``BenchmarkResult``.
    """
    ttft_values = []
    tpot_values = []
    e2e_values = []
    input_tokens = []
    output_tokens = []
    total_llm_time = 0.0

    for row in output_rows:
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            continue

        ttft_ms = metrics.get("time_to_first_token_ms") or metrics.get("time_to_first_token", 0)
        if isinstance(ttft_ms, (int, float)) and ttft_ms > 0:
            ttft_values.append(float(ttft_ms))

        tpot_ms = metrics.get("time_per_output_token_ms") or metrics.get("time_per_output_token", 0)
        if isinstance(tpot_ms, (int, float)) and tpot_ms > 0:
            tpot_values.append(float(tpot_ms))

        e2e_ms = metrics.get("e2e_latency_ms") or metrics.get("e2e_latency", 0)
        if isinstance(e2e_ms, (int, float)) and e2e_ms > 0:
            e2e_values.append(float(e2e_ms))

        num_in = row.get("num_input_tokens", 0)
        if isinstance(num_in, (int, float)) and num_in > 0:
            input_tokens.append(float(num_in))

        num_out = row.get("num_generated_tokens", 0)
        if isinstance(num_out, (int, float)) and num_out > 0:
            output_tokens.append(float(num_out))

        llm_time = row.get("time_taken_llm", 0)
        if isinstance(llm_time, (int, float)) and llm_time > 0:
            total_llm_time += float(llm_time)

    stats = {
        "avg_ttft_ms": statistics.mean(ttft_values) if ttft_values else 0.0,
        "p50_ttft_ms": _percentile(ttft_values, 50) if ttft_values else 0.0,
        "p99_ttft_ms": _percentile(ttft_values, 99) if ttft_values else 0.0,
        "avg_tpot_ms": statistics.mean(tpot_values) if tpot_values else 0.0,
        "p50_tpot_ms": _percentile(tpot_values, 50) if tpot_values else 0.0,
        "p99_tpot_ms": _percentile(tpot_values, 99) if tpot_values else 0.0,
        "avg_e2e_latency_ms": statistics.mean(e2e_values) if e2e_values else 0.0,
        "p50_e2e_latency_ms": _percentile(e2e_values, 50) if e2e_values else 0.0,
        "p99_e2e_latency_ms": _percentile(e2e_values, 99) if e2e_values else 0.0,
        "avg_input_tokens": statistics.mean(input_tokens) if input_tokens else 0.0,
        "avg_output_tokens": statistics.mean(output_tokens) if output_tokens else 0.0,
        "token_throughput": (sum(output_tokens) / total_elapsed_s) if total_elapsed_s > 0 and output_tokens else 0.0,
        "vllm_engine_time_ratio": (total_llm_time / total_elapsed_s) if total_elapsed_s > 0 else 0.0,
    }
    return stats


def build_single_vllm_engine_processor(
    batch_size: int,
    concurrency: int,
    model: str,
    sampling_params: dict = VLLM_SAMPLING_PARAMS,
    pipeline_parallel_size: int = None,
    tensor_parallel_size: int = None,
    distributed_executor_backend: str = None,
):
    """Build vLLM engine processor for single-turn benchmark."""
    config = _build_vllm_engine_config(
        model,
        batch_size,
        concurrency,
        pipeline_parallel_size,
        tensor_parallel_size,
        distributed_executor_backend,
    )
    return build_processor(
        config,
        preprocess=lambda row: dict(
            prompt=row["prompt"],
            sampling_params=sampling_params,
        ),
        postprocess=lambda row: row,
    )


def build_shared_vllm_engine_processor(
    batch_size: int,
    concurrency: int,
    model: str,
    sampling_params: dict = VLLM_SAMPLING_PARAMS,
    pipeline_parallel_size: int = None,
    tensor_parallel_size: int = None,
    distributed_executor_backend: str = None,
):
    """Build vLLM engine processor for multi-turn benchmark."""
    config = _build_vllm_engine_config(
        model,
        batch_size,
        concurrency,
        pipeline_parallel_size,
        tensor_parallel_size,
        distributed_executor_backend,
    )

    processor1 = build_processor(
        config,
        preprocess=lambda row: dict(
            prompt=row["prompt"],
            sampling_params=sampling_params,
        ),
        postprocess=lambda row: {
            "prompt": row["generated_text"]
            if str(row.get("generated_text", "")).strip()
            else row["prompt"]
        },
    )

    processor2 = build_processor(
        config,
        preprocess=lambda row: dict(
            prompt=row["prompt"],
            sampling_params=sampling_params,
        ),
        postprocess=lambda row: row,
    )

    def multi_turn_processor(dataset):
        return processor2(processor1(dataset))

    return multi_turn_processor


def build_classify_processor(
    batch_size: int,
    concurrency: int,
    model: str,
    tokenization_kwargs: dict = CLASSIFY_TOKENIZATION_KWARGS_DEFAULT,
    max_model_len: int = 512,
    distributed_executor_backend: str = None,
):
    """Build vLLM engine processor for classification benchmark."""

    engine_kwargs = VLLM_ENGINE_KWARGS.copy()
    if distributed_executor_backend is not None:
        engine_kwargs["distributed_executor_backend"] = distributed_executor_backend

    # Truncate prompts to max_model_len to avoid errors on long inputs.
    tokenization_kwargs = {**tokenization_kwargs, "max_length": max_model_len}

    config = vLLMEngineProcessorConfig(
        model_source=model,
        task_type="classify",
        batch_size=batch_size,
        concurrency=concurrency,
        chat_template_stage=ChatTemplateStageConfig(enabled=False),
        tokenize_stage=TokenizerStageConfig(enabled=True),
        detokenize_stage=DetokenizeStageConfig(enabled=False),
        engine_kwargs=engine_kwargs,
    )
    return build_processor(
        config,
        preprocess=lambda row: dict(
            prompt=row["prompt"],
            tokenization_kwargs=tokenization_kwargs,
        ),
        postprocess=lambda row: {
            "probs": float(row["embeddings"][0])
            if row.get("embeddings") is not None and len(row["embeddings"]) > 0
            else None,
        },
    )


def setup_serve_deployment(model: str, concurrency: int) -> tuple[str, str]:
    """Set up Ray Serve deployment for hosting the LLM model."""
    deployment_name = "benchmark_deployment"
    app_name = "benchmark_app"

    llm_config = LLMConfig(
        model_loading_config=ModelLoadingConfig(
            model_id=model,
            model_source=model,
        ),
        deployment_config=dict(
            name=deployment_name,
            # To fairly compare with vLLM engine processor, fix the number of replicas to the concurrency level
            autoscaling_config=dict(
                min_replicas=concurrency,
                max_replicas=concurrency,
            ),
        ),
        engine_kwargs=dict(
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            max_num_batched_tokens=4096,
        ),
    )

    override_serve_options = dict(name=deployment_name)
    llm_app = build_llm_deployment(
        llm_config, override_serve_options=override_serve_options
    )
    serve.run(llm_app, name=app_name)

    print("Waiting for Serve deployment to be ready...")
    max_wait_time = 120  # seconds
    wait_time = 0
    while not _is_app_ready(app_name) and wait_time < max_wait_time:
        sleep(5)
        wait_time += 5

    if wait_time >= max_wait_time:
        raise TimeoutError("Deployment failed to become ready within timeout")

    print("Deployment is ready!")
    return deployment_name, app_name


def _is_app_ready(app_name: str) -> bool:
    try:
        serve_status = serve.status()

        if app_name in serve_status.applications:
            app_status = serve_status.applications[app_name]
            if app_status.status == "RUNNING":
                print(f"Application '{app_name}' is RUNNING.")
                return True
            else:
                print(f"Application '{app_name}' status: {app_status.status}")
                return False
        else:
            print(f"Application '{app_name}' not found in Serve status.")
            return False
    except Exception as e:
        print(f"Error checking app status: {e}")
        return False


def build_single_serve_deployment_processor(
    batch_size: int,
    concurrency: int,
    model: str,
    sampling_params: dict = VLLM_SAMPLING_PARAMS,
    deployment_name: str = None,
    app_name: str = None,
    **kwargs,
):
    """Build Serve deployment processor for single-turn benchmark."""
    config = _build_serve_deployment_config(
        batch_size,
        concurrency,
        deployment_name,
        app_name,
    )
    return build_processor(
        config,
        preprocess=lambda row: dict(
            method="completions",
            dtype="CompletionRequest",
            request_kwargs=dict(
                model=model,
                prompt=row["prompt"],
                **sampling_params,
            ),
        ),
        postprocess=lambda row: row,
    )


def build_shared_serve_deployment_processor(
    batch_size: int,
    concurrency: int,
    model: str,
    sampling_params: dict = VLLM_SAMPLING_PARAMS,
    deployment_name: str = None,
    app_name: str = None,
    **kwargs,
):
    """Build Serve deployment processor for multi-turn benchmark."""
    config = _build_serve_deployment_config(
        batch_size,
        concurrency,
        deployment_name,
        app_name,
    )

    processor1 = build_processor(
        config,
        preprocess=lambda row: dict(
            method="completions",
            dtype="CompletionRequest",
            request_kwargs=dict(
                model=model,
                prompt=row["prompt"],
                stream=False,
            ),
        ),
        postprocess=lambda row: {
            # Fall back to original prompt if generated text is empty
            "prompt": (
                row["choices"][0]["text"]
                if row.get("choices") and str(row["choices"][0].get("text", "")).strip()
                else row["prompt"]
            )
        },
    )

    processor2 = build_processor(
        config,
        preprocess=lambda row: dict(
            method="completions",
            dtype="CompletionRequest",
            request_kwargs=dict(
                model=model,
                prompt=row["prompt"],
                stream=False,
            ),
        ),
        postprocess=lambda row: row,
    )

    def multi_turn_processor(dataset):
        return processor2(processor1(dataset))

    return multi_turn_processor


# -----------------------------------------------------------------------------
# Benchmark execution
# -----------------------------------------------------------------------------
def run_processor(
    mode: Mode,
    dataset: data.Dataset,
    builder,
    **kwargs,
) -> BenchmarkResult:
    processor = builder(**kwargs)

    total_samples = dataset.count()

    start = perf_counter()
    output_ds = processor(dataset)
    output_rows = output_ds.take_all()
    elapsed = perf_counter() - start

    # Compute vLLM engine profile metrics from per-request output rows
    stats = _compute_vllm_stats(output_rows, elapsed)

    return BenchmarkResult(
        mode=mode,
        batch_size=kwargs.get("batch_size"),
        concurrency=kwargs.get("concurrency"),
        samples=total_samples,
        elapsed_s=elapsed,
        **stats,
    )


def benchmark(
    mode: Mode,
    dataset: data.Dataset,
    *,
    batch_size: int,
    concurrency: int,
    model: str,
    sampling_params: dict = VLLM_SAMPLING_PARAMS,
    pipeline_parallel_size: int = None,
    tensor_parallel_size: int = None,
    distributed_executor_backend: str = None,
) -> BenchmarkResult:
    mode_to_builder = {
        Mode.VLLM_ENGINE: build_single_vllm_engine_processor,
        Mode.SHARED_VLLM_ENGINE: build_shared_vllm_engine_processor,
        Mode.SERVE_DEPLOYMENT: build_single_serve_deployment_processor,
        Mode.SHARED_SERVE_DEPLOYMENT: build_shared_serve_deployment_processor,
        Mode.CLASSIFY: build_classify_processor,
    }

    if mode not in mode_to_builder:
        raise ValueError(f"Unknown benchmark mode: {mode}")

    builder = mode_to_builder[mode]

    if mode in [Mode.SERVE_DEPLOYMENT, Mode.SHARED_SERVE_DEPLOYMENT]:
        deployment_name, app_name = setup_serve_deployment(model, concurrency)
        try:
            return run_processor(
                mode,
                dataset,
                builder,
                batch_size=batch_size,
                concurrency=concurrency,
                model=model,
                sampling_params=sampling_params,
                deployment_name=deployment_name,
                app_name=app_name,
            )
        finally:
            serve.delete(app_name)
    elif mode == Mode.CLASSIFY:
        return run_processor(
            mode,
            dataset,
            builder,
            batch_size=batch_size,
            concurrency=concurrency,
            model=model,
            distributed_executor_backend=distributed_executor_backend,
        )
    else:
        return run_processor(
            mode,
            dataset,
            builder,
            batch_size=batch_size,
            concurrency=concurrency,
            model=model,
            sampling_params=sampling_params,
            pipeline_parallel_size=pipeline_parallel_size,
            tensor_parallel_size=tensor_parallel_size,
            distributed_executor_backend=distributed_executor_backend,
        )


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="vLLM throughput benchmark")
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in Mode],
        default=Mode.VLLM_ENGINE.value,
        help="Ray Data LLM processor to run benchmarks for",
    )
    # Dataset configuration
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="/home/ubuntu/datasets/Code-feedback-sharegpt-renamed",
        help="Path to dataset on disk",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=1000, help="Number of prompts to process"
    )
    parser.add_argument(
        "--hf-dataset-id",
        type=str,
        default="Crystalcareai/Code-feedback-sharegpt-renamed",
        help="Hugging Face dataset ID to download",
    )
    parser.add_argument(
        "--hf-split",
        type=str,
        default="train",
        help="Hugging Face dataset split to load",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for dataset sampling",
    )
    parser.add_argument(
        "--truncate-prompt",
        type=int,
        default=512,
        help="Maximum prompt length",
    )
    # Engine configuration
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="LLM model to use",
    )
    parser.add_argument(
        "--pipeline-parallel-size",
        type=int,
        default=1,
        help="Pipeline parallel size for vLLM engine",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel size for vLLM engine",
    )
    parser.add_argument(
        "--distributed-executor-backend",
        type=str,
        default=None,
        choices=["ray", "mp", "uni"],
        help="Distributed executor backend for vLLM engine",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum number of tokens to generate per request (default: 100)",
    )
    # Ray Data worker configuration
    parser.add_argument(
        "--batch-size",
        type=int,
        required=True,
        help="Ray Data batch size for processing",
    )
    parser.add_argument(
        "--concurrency", type=int, required=True, help="Ray Data concurrency level"
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args(sys.argv[1:])

    ray.init()
    try:
        dataset = ShareGPTDataset(
            dataset_path=args.dataset_path,
            seed=args.seed,
            hf_dataset_id=args.hf_dataset_id,
            hf_split=args.hf_split,
            truncate_prompt=args.truncate_prompt,
        )
        prompts = dataset.sample(args.num_prompts)

        dataset = data.from_items(prompts)

        sampling_params = VLLM_SAMPLING_PARAMS.copy()
        if args.max_tokens is not None:
            sampling_params["max_tokens"] = args.max_tokens

        result = benchmark(
            Mode(args.mode),
            dataset,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            model=args.model,
            sampling_params=sampling_params,
            pipeline_parallel_size=args.pipeline_parallel_size,
            tensor_parallel_size=args.tensor_parallel_size,
            distributed_executor_backend=args.distributed_executor_backend,
        )
        result.show()
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()