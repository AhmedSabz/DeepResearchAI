
import json
import time
from collections import defaultdict
from statistics import mean
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from evaluation.metrics import (
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k
)


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

VALIDATION_PATH = Path(
    "data/processed/validation_pairs.jsonl"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_validation_data():

    grouped = defaultdict(list)

    with open(VALIDATION_PATH, encoding="utf-8") as file:

        for line in file:

            item = json.loads(line)

            grouped[item["query_id"]].append(item)

    return grouped


def evaluate_model(model, grouped_queries):

    recalls = []
    mrrs = []
    ndcgs = []
    latencies = []

    for query_id, documents in grouped_queries.items():

        pairs = [
            (doc["query"], doc["document"])
            for doc in documents
        ]

        relevant = {
            doc["document_id"]
            for doc in documents
            if doc["label"] == 1.0
        }

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        scores = model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        retrieved = [
            doc["document_id"]
            for doc, score in ranked
        ]

        recalls.append(
            recall_at_k(retrieved, relevant, 5)
        )

        mrrs.append(
            reciprocal_rank(retrieved[:5], relevant)
        )

        ndcgs.append(
            ndcg_at_k(retrieved, relevant, 5)
        )

        latencies.append(elapsed * 1000)

    return {
        "recall@5": mean(recalls),
        "mrr@5": mean(mrrs),
        "ndcg@5": mean(ndcgs),
        "latency_ms": mean(latencies)
    }


def main():

    print("Device:", DEVICE)

    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    grouped_queries = load_validation_data()

    print("Validation queries:", len(grouped_queries))

    model = CrossEncoder(
        MODEL_NAME,
        device=DEVICE,
        max_length=256
    )

    # Warm-up inference before benchmarking.
    model.predict([
        ("Warm-up query", "Warm-up document")
    ])

    if DEVICE == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    results = evaluate_model(
        model,
        grouped_queries
    )

    if DEVICE == "cuda":

        results["peak_gpu_memory_mb"] = (
            torch.cuda.max_memory_allocated() / 1024**2
        )

    print("\nPRETRAINED MODEL BASELINE\n")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    output_dir = Path("evaluation/results")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_dir / "pretrained_baseline.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\nBaseline results saved successfully.")


if __name__ == "__main__":
    main()
