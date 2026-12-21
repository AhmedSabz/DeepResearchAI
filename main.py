
from workflows.graph import build_graph


def main():

    print("Welcome to DeepResearch AI")

    question = input("Enter your research question: ")

    graph = build_graph()

    result = graph.invoke({
        "question": question,
        "research_queries": [],
        "sources": [],
        "context": "",
        "claims": [],
        "knowledge_gaps": [],
        "verified_claims": [],
        "unsupported_claims": [],
        "verification_score": 0.0,
        "answer": ""
    })

    print("\n\nSources:")

    for i, source in enumerate(
        result["sources"], start=1
    ):

        print(f"[{i}] {source['title']}")
        print(source["url"])

    print(
        f"\nVerification score: "
        f"{result['verification_score']:.2%}"
    )


if __name__ == "__main__":
    main()
