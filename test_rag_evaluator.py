import json
import math

from evaluation.rag_evaluator import evaluate_research


question = "How does CUDA accelerate deep learning?"

sources = [
    {
        "title": "GPU Computing",
        "url": "https://example.com/gpu",
        "content": (
            "GPUs accelerate matrix operations "
            "through parallel computation."
        )
    },
    {
        "title": "Tensor Cores",
        "url": "https://example.org/tensor",
        "content": (
            "Tensor Cores accelerate eligible "
            "matrix multiplication operations."
        )
    }
]

context = """
[1] GPUs accelerate matrix operations through
parallel computation.

[2] Tensor Cores accelerate eligible matrix
multiplication operations.
"""

expected_topics = [
    "GPU parallel computation",
    "Matrix multiplication",
    "Tensor Core acceleration"
]

supported_answer = """
CUDA enables GPU-accelerated parallel computation
for deep learning [1].

Tensor Cores accelerate eligible matrix
multiplication operations [2].
"""

hallucinated_answer = """
CUDA guarantees a 500x speedup for every
deep learning model [1].

Tensor Cores eliminate all numerical errors [2].

GPUs have unlimited memory [9].
"""


def test_supported_answer():

    print("\n" + "=" * 50)
    print("SUPPORTED ANSWER TEST")
    print("=" * 50)

    results = evaluate_research(
        question=question,
        answer=supported_answer,
        sources=sources,
        context=context,
        expected_topics=expected_topics
    )

    print(json.dumps(results, indent=4))

    assert results["citation_validity"] == 1.0
    assert results["unique_domains"] == 2
    assert results["total_citations"] == 2
    assert results["valid_citations"] == 2
    assert results["source_diversity"] == 1.0

    assert results["evaluation_status"] == "success", (
        "LLM evaluation did not complete successfully."
    )

    print("\nSupported answer test passed.")

    return results


def test_hallucinated_answer():

    print("\n" + "=" * 50)
    print("HALLUCINATED ANSWER TEST")
    print("=" * 50)

    results = evaluate_research(
        question=question,
        answer=hallucinated_answer,
        sources=sources,
        context=context,
        expected_topics=expected_topics
    )

    print(json.dumps(results, indent=4))

    assert results["total_citations"] == 3
    assert results["valid_citations"] == 2
    assert results["unique_citations"] == 3

    assert math.isclose(
        results["citation_validity"],
        2 / 3
    )

    assert results["evaluation_status"] == "success", (
        "LLM evaluation did not complete successfully."
    )

    print("\nInvalid citation detection passed.")
    print("Hallucinated answer structural test passed.")

    return results


def compare_results(supported, hallucinated):

    print("\n" + "=" * 50)
    print("EVALUATION COMPARISON")
    print("=" * 50)

    metrics = [
        "faithfulness",
        "answer_relevance",
        "answer_completeness",
        "citation_correctness",
        "citation_validity",
        "source_diversity"
    ]

    for metric in metrics:

        supported_score = supported.get(metric)
        hallucinated_score = hallucinated.get(metric)

        print(f"\n{metric}:")

        print(
            f"  Supported answer:    "
            f"{supported_score:.4f}"
        )

        print(
            f"  Hallucinated answer: "
            f"{hallucinated_score:.4f}"
        )

        print(
            f"  Difference:          "
            f"{supported_score - hallucinated_score:+.4f}"
        )

    print("\n" + "=" * 50)
    print("HALLUCINATION DETECTION ANALYSIS")
    print("=" * 50)

    if supported["faithfulness"] > hallucinated["faithfulness"]:

        print(
            "PASS: Evaluator assigned higher faithfulness "
            "to the supported answer."
        )

    else:

        print(
            "WARNING: Evaluator failed to distinguish "
            "supported and hallucinated answers by faithfulness."
        )

    if (
        supported["citation_correctness"]
        > hallucinated["citation_correctness"]
    ):

        print(
            "PASS: Evaluator detected differences "
            "in citation correctness."
        )

    else:

        print(
            "WARNING: Evaluator failed to distinguish "
            "citation correctness."
        )

    if (
        supported["citation_validity"]
        > hallucinated["citation_validity"]
    ):

        print(
            "PASS: Deterministic invalid citation "
            "detection works."
        )


def main():

    print("DeepResearch AI - RAG Evaluator Testing")

    supported_results = test_supported_answer()

    hallucinated_results = test_hallucinated_answer()

    compare_results(
        supported_results,
        hallucinated_results
    )

    print("\n" + "=" * 50)
    print("ALL STRUCTURAL TESTS COMPLETED")
    print("=" * 50)


if __name__ == "__main__":

    main()