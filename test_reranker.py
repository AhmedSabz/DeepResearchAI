
import math

from core.config import (
    print_config,
    MODEL_PATH,
    FINETUNED_MODEL
)

from retrieval.reranker import Reranker


def main():

    print_config()

    reranker = Reranker()

    query = (
        "How does CUDA accelerate transformer training?"
    )

    documents = [
        {
            "id": "1",
            "content": (
                "CUDA enables parallel GPU computation "
                "for transformer matrix multiplications."
            )
        },
        {
            "id": "2",
            "content": (
                "Pasta is a popular Italian food."
            )
        },
        {
            "id": "3",
            "content": (
                "Mixed-precision training reduces GPU "
                "memory requirements and accelerates "
                "eligible tensor computations."
            )
        },
        {
            "id": "4",
            "content": (
                "The ocean contains many marine species."
            )
        }
    ]

    results = reranker.rerank(
        query,
        documents,
        top_k=4
    )

    print("\nRERANKING RESULTS\n")

    for result in results:

        print("Document:", result["id"])
        print("Score:", result["rerank_score"])
        print("Content:", result["content"])
        print()

    assert len(results) == 4

    assert all(
        math.isfinite(doc["rerank_score"])
        for doc in results
    )

    scores = [
        doc["rerank_score"]
        for doc in results
    ]

    assert scores == sorted(
        scores, reverse=True
    )

    assert reranker.rerank(query, []) == []

    assert len(
        reranker.rerank(query, documents, top_k=2)
    ) == 2

    assert MODEL_PATH == str(FINETUNED_MODEL), (
        "Fine-tuned checkpoint was not selected."
    )

    print("Fine-tuned checkpoint verified.")
    print("Structural integration tests passed.")

    if results[0]["id"] not in {"1", "3"}:

        print(
            "Warning: unexpected top-ranked document."
        )


if __name__ == "__main__":

    main()
