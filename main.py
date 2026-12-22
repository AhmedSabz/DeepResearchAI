import re

from workflows.graph import build_graph


MAX_RESEARCH_ROUNDS = 3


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

        "max_rounds": MAX_RESEARCH_ROUNDS,

        "termination_reason": "",

        "answer": ""
    }


def print_sources(result):

    answer = result.get("answer", "")

    sources = result.get("sources", [])

    # Display only sources cited in the report.
    cited_ids = sorted(set(
        int(source_id)
        for source_id in re.findall(
            r"\[(\d+)\]",
            answer
        )
        if 1 <= int(source_id) <= len(sources)
    ))

    print("\nSources:")

    if not cited_ids:

        print("No sources cited in the report.")

        return

    for source_id in cited_ids:

        source = sources[source_id - 1]

        print(
            f"[{source_id}] "
            f"{source['title']}"
        )

        print(source["url"])

        print()


def print_statistics(result):

    print("\n" + "=" * 45)

    print("RESEARCH STATISTICS")

    print("=" * 45)

    print(
        f"Research rounds: "
        f"{result['research_round']}"
    )

    print(
        f"Search queries executed: "
        f"{len(result['previous_queries'])}"
    )

    print(
        f"Unique sources collected: "
        f"{len(result['all_sources'])}"
    )

    print(
        f"Retained evidence passages: "
        f"{len(result['sources'])}"
    )

    print(
        f"Total retained verified claims: "
        f"{len(result['verified_claims'])}"
    )

    print(
        f"Final round verification score: "
        f"{result['verification_score']:.2%}"
    )

    print(
        f"Termination reason: "
        f"{result['termination_reason']}"
    )

    if result["knowledge_gaps"]:

        print("\nRemaining knowledge gaps:")

        for gap in result["knowledge_gaps"]:

            print(f"- {gap}")

    if result["unsupported_claims"]:

        print(
            "\nUnsupported claims "
            "from the final round:"
        )

        for claim in result["unsupported_claims"]:

            print(f"- {claim}")


def main():

    print("Welcome to DeepResearch AI")

    question = input(
        "Enter your research question: "
    ).strip()

    if not question:

        print("Research question cannot be empty.")

        return

    graph = build_graph()

    initial_state = create_initial_state(
        question
    )

    result = graph.invoke(
        initial_state,
        config={
            "recursion_limit": 40
        }
    )

    print("\n" + "=" * 60)

    print("FINAL RESEARCH REPORT")

    print("=" * 60 + "\n")

    # Explicitly print the generated report.
    print(result["answer"])

    print_sources(result)

    print_statistics(result)


if __name__ == "__main__":

    main()