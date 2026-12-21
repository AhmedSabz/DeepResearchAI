import json

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("evaluation/results")


def main():

    with open(
        RESULTS_DIR / "research_benchmark.json",
        encoding="utf-8"
    ) as file:

        results = json.load(file)

    df = pd.DataFrame(results)

    metrics = [
        "faithfulness",
        "answer_relevance",
        "answer_completeness",
        "citation_correctness",
        "citation_validity"
    ]

    available = [
        metric
        for metric in metrics
        if metric in df.columns
    ]

    if not available:
        raise RuntimeError(
            "No quality metrics are available."
        )

    print("\nRESEARCH QUALITY RESULTS\n")

    print(
        df[["id"] + available]
        .round(4)
        .to_string(index=False)
    )

    ax = df.set_index("id")[available].plot(
        kind="bar",
        figsize=(13, 7),
        width=0.8
    )

    plt.title(
        "DeepResearch AI - Research Quality Evaluation",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Research Question")
    plt.ylabel("Evaluation Score")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            fontsize=8,
            padding=2
        )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR / "research_quality.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nGraph saved to: {output_path}")

    # Aggregate quality metrics
    averages = df[available].mean()

    print("\nAVERAGE QUALITY METRICS\n")
    print(averages.round(4))

    ax = averages.plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title(
        "DeepResearch AI - Average Research Quality",
        fontsize=16,
        fontweight="bold"
    )

    plt.ylabel("Average Evaluation Score")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.4f",
            padding=3
        )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR / "research_quality_average.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nGraph saved to: {output_path}")


if __name__ == "__main__":

    main()