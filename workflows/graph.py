import re

from langgraph.graph import StateGraph, START, END

from retrieval.pipeline import retrieve_documents
from workflows.state import ResearchState

from agents.planner import create_research_plan
from agents.researcher import execute_research_plan
from agents.analyzer import analyze_evidence
from agents.verifier import verify_claims
from agents.reflection import generate_followup_queries


def planning_node(state: ResearchState):

    print("\n[Planning Agent] Creating research plan...")

    queries = create_research_plan(
        state["question"]
    )

    print("\nResearch plan:")

    for i, query in enumerate(queries, start=1):

        print(f"{i}. {query}")

    return {
        "research_queries": queries
    }


def research_node(state: ResearchState):

    research_round = state["research_round"] + 1

    print(f"\n[Research Agent] Round {research_round}")

    new_sources = execute_research_plan(
        state["research_queries"]
    )

    combined_sources = {
        source["url"]: source
        for source in state["all_sources"]
    }

    for source in new_sources:

        combined_sources[source["url"]] = source

    previous_queries = list(dict.fromkeys(
        state["previous_queries"]
        + state["research_queries"]
    ))

    print(
        f"Total accumulated sources: "
        f"{len(combined_sources)}"
    )

    return {
        "all_sources": list(
            combined_sources.values()
        ),

        "previous_queries": previous_queries,

        "research_round": research_round
    }


def context_node(state: ResearchState):

    print(
        "\n[Retrieval Node] "
        "Retrieving accumulated evidence..."
    )

    results = retrieve_documents(
        query=state["question"],
        sources=state["all_sources"],
        top_k=5,
        candidate_k=15
    )

    # Preserve previous evidence passages.
    accumulated_passages = list(
        state.get("sources", [])
    )

    existing_passages = {
        (
            source["url"],
            source["content"]
        )
        for source in accumulated_passages
    }

    new_passage_count = 0

    for source in results:

        key = (
            source["url"],
            source["content"]
        )

        if key not in existing_passages:

            accumulated_passages.append(source)

            existing_passages.add(key)

            new_passage_count += 1

        print(
            f"Retrieved: {source['title']} "
            f"| Rerank: "
            f"{source['rerank_score']:.4f}"
        )

    # Preserve stable citation identifiers.
    context = ""

    for i, source in enumerate(
        accumulated_passages,
        start=1
    ):

        context += f"""
Source [{i}]
Title: {source['title']}
URL: {source['url']}
Content: {source['content']}
"""

    print(
        f"New evidence passages: "
        f"{new_passage_count}"
    )

    print(
        f"Total accumulated passages: "
        f"{len(accumulated_passages)}"
    )

    return {
        "context": context,

        "sources": accumulated_passages,

        "new_passage_count": new_passage_count
    }


def analysis_node(state: ResearchState):

    print(
        "\n[Analysis Agent] Analyzing evidence..."
    )

    if not state["context"].strip():

        return {
            "claims": [],
            "knowledge_gaps": [
                "No research evidence retrieved."
            ]
        }

    analysis = analyze_evidence(
        question=state["question"],
        context=state["context"]
    )

    print("\nExtracted claims:")

    for claim in analysis["claims"]:

        print(f"- {claim}")

    print("\nKnowledge gaps:")

    for gap in analysis["knowledge_gaps"]:

        print(f"- {gap}")

    return analysis


def normalize_claim(claim):

    return " ".join(
        claim.lower().split()
    ).rstrip(".")


def verification_node(state: ResearchState):

    print(
        "\n[Verification Agent] Verifying claims..."
    )

    previous_claims = state.get(
        "verified_claims",
        []
    )

    verification = verify_claims(
        claims=state["claims"],
        context=state["context"],
        source_count=len(state["sources"]),
        sources=state["sources"]
    )

    new_verified_claims = verification[
        "verified_claims"
    ]

    # Preserve verified claims from previous rounds.
    accumulated_claims = {
        normalize_claim(item["claim"]): item
        for item in previous_claims
    }

    # Add newly verified findings.
    for item in new_verified_claims:

        key = normalize_claim(
            item["claim"]
        )

        accumulated_claims[key] = item

    # Detect inconsistent verification decisions.
    disputed_claims = []

    for claim in verification["unsupported_claims"]:

        key = normalize_claim(claim)

        if key in accumulated_claims:

            disputed_claims.append(claim)

            print(
                "[Verification] Inconsistent judgment "
                "for previously accepted claim:"
            )

            print(f"- {claim}")

    knowledge_gaps = list(
        state["knowledge_gaps"]
    )

    # Conservatively exclude disputed claims
    # and explicitly communicate uncertainty.
    for claim in disputed_claims:

        knowledge_gaps.append(
            "Verification was inconsistent across "
            f"research rounds for this finding: {claim}"
        )

        accumulated_claims.pop(
            normalize_claim(claim),
            None
        )

    verified_claims = list(
        accumulated_claims.values()
    )

    knowledge_gaps = list(
        dict.fromkeys(knowledge_gaps)
    )

    print(
        f"\nCurrent round verification score: "
        f"{verification['verification_score']:.2%}"
    )

    print(
        f"Previously verified claims: "
        f"{len(previous_claims)}"
    )

    print(
        f"Newly verified claims: "
        f"{len(new_verified_claims)}"
    )

    print(
        f"Disputed claims: "
        f"{len(disputed_claims)}"
    )

    print(
        f"Total retained verified claims: "
        f"{len(verified_claims)}"
    )

    print("\nAccumulated supported claims:")

    for item in verified_claims:

        citations = " ".join(
            f"[{sid}]"
            for sid in item["source_ids"]
        )

        print(
            f"- {item['claim']} {citations}"
        )

    print("\nUnsupported claims:")

    for claim in verification["unsupported_claims"]:

        print(f"- {claim}")

    return {
        "verified_claims": verified_claims,

        "unsupported_claims": verification[
            "unsupported_claims"
        ],

        "verification_score": verification[
            "verification_score"
        ],

        "knowledge_gaps": knowledge_gaps
    }


def decide_next_step(state: ResearchState):

    sufficient_evidence = (
        bool(state["verified_claims"])
        and state["verification_score"] >= 0.8
        and not state["knowledge_gaps"]
    )

    if sufficient_evidence:

        print(
            "\n[Decision] "
            "Sufficient evidence collected."
        )

        return "generation"

    if (
        state["research_round"]
        >= state["max_rounds"]
    ):

        print(
            "\n[Decision] "
            "Maximum research rounds reached."
        )

        return "generation"

    # Stop when additional research
    # produces no new evidence passages.
    if (
        state["research_round"] >= 2
        and state.get("new_passage_count", -1) == 0
    ):

        print(
            "\n[Decision] "
            "Research stagnation detected."
        )

        return "generation"

    print(
        "\n[Decision] "
        "Additional research required."
    )

    return "reflection"


def reflection_node(state: ResearchState):

    print(
        "\n[Reflection Agent] "
        "Evaluating knowledge gaps..."
    )

    queries = generate_followup_queries(
        question=state["question"],
        knowledge_gaps=state["knowledge_gaps"],
        unsupported_claims=state["unsupported_claims"],
        previous_queries=state["previous_queries"]
    )

    if not queries:

        print(
            "No new research queries generated."
        )

        return {
            "research_queries": [],

            "termination_reason": "No new queries"
        }

    print("\nFollow-up research queries:")

    for i, query in enumerate(queries, start=1):

        print(f"{i}. {query}")

    return {
        "research_queries": queries
    }


def route_after_reflection(state: ResearchState):

    if state["research_queries"]:

        return "research"

    return "generation"


def determine_termination_reason(state):

    if state["termination_reason"]:

        return state["termination_reason"]

    if (
        state["verified_claims"]
        and state["verification_score"] >= 0.8
        and not state["knowledge_gaps"]
    ):

        return "Evidence requirements satisfied"

    if (
        state["research_round"]
        >= state["max_rounds"]
    ):

        return "Maximum research rounds reached"

    if (
        state["research_round"] >= 2
        and state.get("new_passage_count", -1) == 0
    ):

        return "Research stagnation detected"

    return "Research concluded"


def build_grounded_report(state):

    lines = [
        "# Research Report",
        "",
        "## Research Question",
        "",
        re.sub(
            r"\[\d+\]",
            "",
            state["question"]
        ),
        "",
        "## Introduction",
        "",
        (
            "This report presents findings accepted "
            "by the evidence verification process. "
            "Each finding is linked to its supporting "
            "retrieved passages."
        ),
        "",
        "## Key Findings",
        ""
    ]

    valid_claims = []

    seen_claims = set()

    source_count = len(state["sources"])

    for item in state["verified_claims"]:

        claim = item.get(
            "claim",
            ""
        ).strip()

        if not claim:
            continue

        # Prevent embedded citation markers.
        if re.search(r"\[\d+\]", claim):
            continue

        key = normalize_claim(claim)

        if key in seen_claims:
            continue

        source_ids = [
            sid
            for sid in item.get("source_ids", [])
            if type(sid) is int
            and 1 <= sid <= source_count
        ]

        source_ids = list(
            dict.fromkeys(source_ids)
        )

        if not source_ids:
            continue

        citations = " ".join(
            f"[{sid}]"
            for sid in source_ids
        )

        seen_claims.add(key)

        valid_claims.append({
            "claim": claim,

            "citations": citations
        })

    if not valid_claims:

        lines.append(
            "Insufficient verified evidence to "
            "generate reliable research findings."
        )

        lines.append("")

    else:

        for index, item in enumerate(
            valid_claims,
            start=1
        ):

            lines.append(
                f"{index}. "
                f"{item['claim']} "
                f"{item['citations']}"
            )

            lines.append("")

    lines.extend([
        "## Remaining Knowledge Gaps",
        ""
    ])

    if state["knowledge_gaps"]:

        for gap in state["knowledge_gaps"]:

            gap = re.sub(
                r"\[\d+\]",
                "",
                gap
            ).strip()

            lines.append(f"- {gap}")

    else:

        lines.append(
            "No additional knowledge gaps were "
            "identified by the analysis agent."
        )

    lines.extend([
        "",
        "## Research Limitations",
        ""
    ])

    unsupported_count = len(
        state["unsupported_claims"]
    )

    lines.append(
        f"- Candidate claims rejected during "
        f"the final verification round: "
        f"{unsupported_count}."
    )

    lines.append(
        "- Findings depend on the quality and "
        "coverage of the retrieved evidence."
    )

    lines.append(
        "- Automated verification does not "
        "guarantee factual correctness."
    )

    lines.append(
        "- Claims with inconsistent verification "
        "judgments are excluded when disputed."
    )

    lines.extend([
        "",
        "## Conclusion",
        "",
        (
            f"The research process produced "
            f"{len(valid_claims)} evidence-linked "
            f"findings. These findings should be "
            f"interpreted alongside the stated "
            f"knowledge gaps and limitations."
        ),
        "",
        "## Research Status",
        "",
        (
            f"- Research rounds: "
            f"{state['research_round']}"
        ),
        (
            f"- Search queries attempted: "
            f"{len(state['previous_queries'])}"
        ),
        (
            f"- Sources collected: "
            f"{len(state['all_sources'])}"
        ),
        (
            f"- Retained evidence passages: "
            f"{len(state['sources'])}"
        ),
        (
            f"- Termination reason: "
            f"{determine_termination_reason(state)}"
        )
    ])

    return "\n".join(lines)


def generation_node(state: ResearchState):

    print(
        "\n[Report Agent] "
        "Generating citation-grounded report...\n"
    )

    reason = determine_termination_reason(state)

    answer = build_grounded_report(state)

    return {
        "answer": answer,

        "termination_reason": reason
    }


def build_graph():

    builder = StateGraph(ResearchState)

    builder.add_node(
        "planning",
        planning_node
    )

    builder.add_node(
        "research",
        research_node
    )

    builder.add_node(
        "context",
        context_node
    )

    builder.add_node(
        "analysis",
        analysis_node
    )

    builder.add_node(
        "verification",
        verification_node
    )

    builder.add_node(
        "reflection",
        reflection_node
    )

    builder.add_node(
        "generation",
        generation_node
    )

    builder.add_edge(
        START,
        "planning"
    )

    builder.add_edge(
        "planning",
        "research"
    )

    builder.add_edge(
        "research",
        "context"
    )

    builder.add_edge(
        "context",
        "analysis"
    )

    builder.add_edge(
        "analysis",
        "verification"
    )

    builder.add_conditional_edges(
        "verification",
        decide_next_step,
        {
            "reflection": "reflection",
            "generation": "generation"
        }
    )

    builder.add_conditional_edges(
        "reflection",
        route_after_reflection,
        {
            "research": "research",
            "generation": "generation"
        }
    )

    builder.add_edge(
        "generation",
        END
    )

    return builder.compile()