import argparse
import json
import time

from pathlib import Path
from statistics import mean

from evaluation.research_dataset import (
    RESEARCH_DATASET
)

from evaluation.rag_evaluator import (
    evaluate_research
)

#from workflows.graph import graph

from workflows.graph import build_graph
graph = build_graph()
RESULTS_DIR = Path("evaluation/results")

REPORTS_DIR = RESULTS_DIR / "research_reports"

MAX_ROUNDS = 3

METRICS = [
    "faithfulness",
    "answer_relevance",
    "answer_completeness",
    "citation_correctness",
    "citation_validity",
    "source_diversity",
    "research_latency_seconds",
    "evaluation_latency_seconds",
    "research_rounds",
    "search_queries",
    "unique_sources",
    "verification_score"
]


def create_initial_state(question):

    return {
        "question": question,
        "research_queries": [],
        "previous_queries": [],
        "all_sources": [],
        "sources": [],
        "context": "",
        "claims": [],
        "knowledge_gaps": [],
        "verified_claims": [],
        "unsupported_claims": [],
        "verification_score": 0.0,
        "research_round": 0,
        "max_rounds": MAX_ROUNDS,
        "termination_reason": "",
        "answer": ""
    }


def save_json(data, path):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def benchmark_question(example):

    question_id = example["id"]

    question = example["question"]

    expected_topics = example["expected_topics"]

    print("\n" + "=" * 60)
    print(f"BENCHMARK QUESTION: {question_id}")
    print(question)
    print("=" * 60)

    initial_state = create_initial_state(question)

    start = time.perf_counter()

    final_state = graph.invoke(
        initial_state,
        config={
            "recursion_limit": 40
        }
    )

    research_latency = (
        time.perf_counter() - start
    )

    answer = final_state.get("answer", "")

    sources = final_state.get("sources", [])

    context = final_state.get("context", "")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Research report is empty.")

    if not sources or not context:
        raise ValueError("Research evidence is missing.")

    print("\nEvaluating generated research report...")

    evaluation_start = time.perf_counter()

    quality_metrics = evaluate_research(
        question=question,
        answer=answer,
        sources=sources,
        context=context,
        expected_topics=expected_topics
    )

    evaluation_latency = (
        time.perf_counter() - evaluation_start
    )

    result = {
        "id": question_id,
        "question": question,

        **quality_metrics,

        "research_latency_seconds": research_latency,

        "evaluation_latency_seconds": evaluation_latency,

        "research_rounds": final_state.get(
            "research_round", 0
        ),

        "search_queries": len(
            final_state.get(
                "previous_queries", []
            )
        ),

        "unique_sources": len(
            final_state.get(
                "all_sources", []
            )
        ),

        "verified_claims": len(
            final_state.get(
                "verified_claims", []
            )
        ),

        "verification_score": final_state.get(
            "verification_score"
        ),

        "termination_reason": final_state.get(
            "termination_reason", ""
        ),

        "knowledge_gaps": final_state.get(
            "knowledge_gaps", []
        )
    }

    report = {
        "question_id": question_id,
        "question": question,
        "expected_topics": expected_topics,
        "answer": answer,
        "sources": sources,
        "context": context,
        "evaluation": result
    }

    save_json(
        report,
        REPORTS_DIR / f"{question_id}.json"
    )

    print("\nQUESTION EVALUATION RESULTS")

    for metric in METRICS:

        value = result.get(metric)

        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")

        else:
            print(f"{metric}: unavailable")

    return result


def calculate_summary(results):

    summary = {
        "total_questions": len(results),
        "successful_evaluations": sum(
            result.get("evaluation_status") == "success"
            for result in results
        ),
        "metric_sample_counts": {}
    }

    for metric in METRICS:

        values = [
            result[metric]
            for result in results
            if isinstance(
                result.get(metric),
                (int, float)
            )
        ]

        summary[metric] = (
            mean(values)
            if values
            else None
        )

        summary["metric_sample_counts"][metric] = len(
            values
        )

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=len(RESEARCH_DATASET)
    )

    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be positive")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = RESEARCH_DATASET[:args.limit]

    results = []

    print("DeepResearch AI")
    print("End-to-End Research Benchmark")
    print("Questions:", len(dataset))

    for example in dataset:

        try:

            result = benchmark_question(example)

        except Exception as error:

            print(
                f"Benchmark failed for "
                f"{example['id']}: {error}"
            )

            result = {
                "id": example["id"],
                "question": example["question"],
                "evaluation_status": "failed",
                "error": str(error)
            }

        results.append(result)

        save_json(
            results,
            RESULTS_DIR / "research_benchmark.json"
        )

    summary = calculate_summary(results)

    save_json(
        summary,
        RESULTS_DIR / "research_summary.json"
    )

    print("\n" + "=" * 60)
    print("AGGREGATE RESEARCH BENCHMARK")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nResearch benchmark completed.")


if __name__ == "__main__":

    main()