
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_PATH = "models/finetuned-reranker"

DATA_PATH = Path(
    "data/processed/validation_pairs.jsonl"
)

RESULTS_DIR = Path("evaluation/results")

BATCH_SIZES = [1, 8, 16, 32, 64]

MAX_LENGTH = 256

WARMUP_RUNS = 5
BENCHMARK_RUNS = 20

SEED = 42


def load_pairs():

    with open(DATA_PATH, encoding="utf-8") as file:

        examples = [
            json.loads(line)
            for line in file
        ]

    rng = np.random.default_rng(SEED)

    indices = rng.permutation(len(examples))

    examples = [
        examples[i]
        for i in indices
    ]

    return examples[:max(BATCH_SIZES)]


def synchronize(device):

    if device == "cuda":

        torch.cuda.synchronize()


@torch.inference_mode()
def benchmark_configuration(
    model,
    tokenizer,
    examples,
    device,
    precision,
    batch_size
):

    batch = examples[:batch_size]

    queries = [
        item["query"] for item in batch
    ]

    documents = [
        item["document"] for item in batch
    ]

    # Tokenize outside the timed region.
    inputs = tokenizer(
        queries,
        documents,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Warm up the model.
    for _ in range(WARMUP_RUNS):

        model(**inputs)

    synchronize(device)

    if device == "cuda":

        torch.cuda.reset_peak_memory_stats()

    latencies = []

    for _ in range(BENCHMARK_RUNS):

        synchronize(device)

        start = time.perf_counter()

        outputs = model(**inputs)

        synchronize(device)

        elapsed = time.perf_counter() - start

        latencies.append(elapsed)

    total_time = sum(latencies)

    throughput = (
        batch_size * BENCHMARK_RUNS
        / total_time
    )

    mean_latency = np.mean(latencies) * 1000

    p95_latency = (
        np.percentile(latencies, 95) * 1000
    )

    peak_memory = None

    if device == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

    result = {
        "device": device,
        "precision": precision,
        "batch_size": batch_size,
        "mean_latency_ms": float(mean_latency),
        "p95_latency_ms": float(p95_latency),
        "throughput_pairs_per_sec": float(throughput),
        "peak_gpu_memory_mib": peak_memory
    }

    scores = (
        outputs.logits
        .reshape(-1)
        .float()
        .cpu()
        .numpy()
    )

    return result, scores


def main():

    assert torch.cuda.is_available(), (
        "Enable a CUDA GPU runtime."
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("CPU threads:", torch.get_num_threads())

    examples = load_pairs()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    configurations = [
        ("cpu", "fp32", torch.float32),
        ("cuda", "fp32", torch.float32),
        ("cuda", "fp16", torch.float16)
    ]

    results = []
    reference_scores = {}

    for device, precision, dtype in configurations:

        print(
            f"\nLoading {device.upper()} "
            f"{precision.upper()} model..."
        )

        model = (
            AutoModelForSequenceClassification
            .from_pretrained(MODEL_PATH)
            .to(device=device, dtype=dtype)
        )

        model.eval()

        for batch_size in BATCH_SIZES:

            result, scores = benchmark_configuration(
                model,
                tokenizer,
                examples,
                device,
                precision,
                batch_size
            )

            if device == "cpu":

                reference_scores[batch_size] = scores

                result["max_logit_difference"] = 0.0
                result["mean_logit_difference"] = 0.0

            else:

                difference = np.abs(
                    scores
                    - reference_scores[batch_size]
                )

                result["max_logit_difference"] = float(
                    np.max(difference)
                )

                result["mean_logit_difference"] = float(
                    np.mean(difference)
                )

            results.append(result)

            print(
                f"{device.upper()} "
                f"{precision.upper()} "
                f"| Batch: {batch_size:2d} "
                f"| Latency: "
                f"{result['mean_latency_ms']:.2f} ms "
                f"| Throughput: "
                f"{result['throughput_pairs_per_sec']:.2f} "
                f"pairs/s",
                flush=True
            )

            with open(
                RESULTS_DIR / "gpu_benchmark.json",
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    results,
                    file,
                    indent=4
                )

        del model

        gc.collect()

        torch.cuda.empty_cache()

    metadata = {
        "gpu": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
        "sequence_length": MAX_LENGTH,
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs": BENCHMARK_RUNS,
        "model": MODEL_PATH
    }

    with open(
        RESULTS_DIR / "gpu_benchmark_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nGPU benchmark completed successfully.")


if __name__ == "__main__":

    main()
