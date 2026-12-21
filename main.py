
from workflows.graph import build_graph


def main():

    print("Welcome to DeepResearch AI")

    question = input("Enter your research question: ").strip()

    if not question:
        print("Please enter a research question.")
        return

    graph = build_graph()

    result = graph.invoke(
        {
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
            "max_rounds": 3,
            "termination_reason": "",
            "answer": ""
        },
        config={"recursion_limit": 40}
    )

    print("\n\nSources:")

    for i, source in enumerate(
        result["sources"], start=1
    ):

        print(f"[{i}] {source['title']}")
        print(source["url"])

    print("\n" + "=" * 45)
    print("RESEARCH STATISTICS")
    print("=" * 45)

    print(
        "Research rounds:",
        result["research_round"]
    )

    print(
        "Search queries executed:",
        len(result["previous_queries"])
    )

    print(
        "Unique sources collected:",
        len(result["all_sources"])
    )

    print(
        "Final passages retrieved:",
        len(result["sources"])
    )

    print(
        "Verified claims:",
        len(result["verified_claims"])
    )

    print(
        f"Verification score: "
        f"{result['verification_score']:.2%}"
    )

    print(
        "Termination reason:",
        result["termination_reason"]
    )

    if result["knowledge_gaps"]:

        print("\nRemaining knowledge gaps:")

        for gap in result["knowledge_gaps"]:
            print(f"- {gap}")

    if result["unsupported_claims"]:

        print("\nUnsupported claims:")

        for claim in result["unsupported_claims"]:
            print(f"- {claim}")


if __name__ == "__main__":
    main()
