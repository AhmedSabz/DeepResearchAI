
import gc
import json
from pathlib import Path

import torch

from core.config import FINETUNED_MODEL

from retrieval.reranker import Reranker

from training.baseline import (
    load_validation_data,
    evaluate_model
)


RESULTS_DIR = Path("evaluation/results")


def main():

    assert torch.cuda.is_available(), (
        "CUDA GPU required."
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    grouped = load_validation_data()

    results = {}

    for precision in ["fp32", "fp16"]:

        print(f"\nEvaluating {precision.upper()}")

        reranker = Reranker(
            model_name=str(FINETUNED_MODEL),
            device="cuda",
            precision=precision,
            batch_size=32
        )

        # Adapt the reranker interface to the
        # existing validation evaluation function.
        class Adapter:

            def predict(self, pairs, **kwargs):
                return reranker.predict(pairs)

        adapter = Adapter()

        adapter.predict([
            ("Warm-up query", "Warm-up document")
        ])

        torch.cuda.synchronize()

        metrics = evaluate_model(
            adapter,
            grouped
        )

        results[precision] = metrics

        for metric, value in metrics.items():

            print(f"{metric}: {value:.6f}")

        del adapter, reranker

        gc.collect()
        torch.cuda.empty_cache()

    print("\nFP16 QUALITY COMPARISON")

    for metric in [
        "recall@5",
        "mrr@5",
        "ndcg@5"
    ]:

        change = (
            results["fp16"][metric]
            - results["fp32"][metric]
        )

        print(
            f"{metric}: "
            f"{change:+.6f}"
        )

    with open(
        RESULTS_DIR / "precision_benchmark.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\nPrecision evaluation complete.")


if __name__ == "__main__":

    main()
