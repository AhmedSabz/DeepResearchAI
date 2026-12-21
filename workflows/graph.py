
from langgraph.graph import StateGraph, START, END
from retrieval.pipeline import retrieve_documents
from workflows.state import ResearchState
from tools.web_search import search_web
from core.llm import generate_response
from agents.planner import create_research_plan
from agents.researcher import execute_research_plan
from agents.analyzer import analyze_evidence
from agents.verifier import verify_claims
from agents.reflection import generate_followup_queries
def verification_node(state: ResearchState):

    print("\n[Verification Agent] Verifying claims...")

    verification = verify_claims(
        claims=state["claims"],
        context=state["context"],
        source_count=len(state["sources"])
    )

    print(
        f"Verification score: "
        f"{verification['verification_score']:.2%}"
    )

    print("\nSupported claims:")

    for item in verification["verified_claims"]:
        print(f"- {item['claim']}")

    print("\nUnsupported claims:")

    for claim in verification["unsupported_claims"]:
        print(f"- {claim}")

    return verification

def analysis_node(state: ResearchState):

    print("\n[Analysis Agent] Analyzing evidence...")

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



def decide_next_step(state: ResearchState):

    sufficient_evidence = (
        bool(state["verified_claims"])
        and state["verification_score"] >= 0.8
        and not state["knowledge_gaps"]
    )

    if sufficient_evidence:

        print("\n[Decision] Sufficient evidence collected.")

        return "generation"

    if state["research_round"] >= state["max_rounds"]:

        print("\n[Decision] Maximum research rounds reached.")

        return "generation"

    print("\n[Decision] Additional research required.")

    return "reflection"


def reflection_node(state: ResearchState):

    print("\n[Reflection Agent] Evaluating knowledge gaps...")

    queries = generate_followup_queries(
        question=state["question"],
        knowledge_gaps=state["knowledge_gaps"],
        unsupported_claims=state["unsupported_claims"],
        previous_queries=state["previous_queries"]
    )

    if not queries:

        print("No new research queries generated.")

        return {
            "research_queries": [],
            "termination_reason": "No new queries"
        }

    print("\nFollow-up research queries:")

    for i, query in enumerate(queries, start=1):

        print(f"{i}. {query}")

    return {"research_queries": queries}


def route_after_reflection(state: ResearchState):

    if state["research_queries"]:
        return "research"

    return "generation"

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





def planning_node(state: ResearchState):

    print("\n[Planning Agent] Creating research plan...")

    queries = create_research_plan(
        state["question"]
    )

    print("\nResearch plan:")

    for i, query in enumerate(queries, start=1):

        print(f"{i}. {query}")

    return {"research_queries": queries}


def context_node(state: ResearchState):

    print("\n[Retrieval Node] Retrieving accumulated evidence...")

    results = retrieve_documents(
        query=state["question"],
        sources=state["all_sources"],
        top_k=5,
        candidate_k=15
    )

    context = ""

    for i, source in enumerate(results, start=1):

        print(
            f"Retrieved: {source['title']} "
            f"| Rerank: {source['rerank_score']:.4f}"
        )

        context += f"""
Source [{i}]
Title: {source['title']}
URL: {source['url']}
Content: {source['content']}
"""

    return {
        "context": context,
        "sources": results
    }


def generation_node(state: ResearchState):

    print("\n[Report Agent] Generating report...\n")

    # Determine why the research process terminated.
    reason = state["termination_reason"]

    if not reason:

        if (
            state["verified_claims"]
            and state["verification_score"] >= 0.8
            and not state["knowledge_gaps"]
        ):
            reason = "Evidence requirements satisfied"

        elif state["research_round"] >= state["max_rounds"]:
            reason = "Maximum research rounds reached"

        else:
            reason = "Research concluded"

    # Handle insufficient verified evidence.
    if not state["verified_claims"]:

        answer = (
            "Insufficient verified evidence to "
            "generate a reliable research report."
        )

        print(answer)

        return {
            "answer": answer,
            "termination_reason": reason
        }

    # Build context using supported claims and citations.
    verified_context = ""

    for item in state["verified_claims"]:

        citations = " ".join(
            f"[{sid}]"
            for sid in item["source_ids"]
        )

        verified_context += (
            f"{item['claim']} {citations}\n"
        )

    # Construct the final report generation prompt.
    prompt = f"""
You are a research report writing agent.

Generate a structured research report using
only the supported findings below.

Requirements:
- Include an introduction and key findings.
- Preserve the provided citation numbers.
- Do not introduce new factual claims.
- Acknowledge missing information.
- Clearly communicate research limitations.
- Keep the report concise.
- Answer every part of the original research question.
- Use only claims supported by the supplied evidence.
- Include citations using the supplied source identifiers.
- Do not invent statistics, findings, or citations.
- Explicitly acknowledge unanswered parts of the question.
- Avoid repeating the same findings.
- Keep the report concise and under 600 words.
- Finish with a complete conclusion.

Research question:
{state["question"]}

Supported findings:
{verified_context}

Knowledge gaps:
{state["knowledge_gaps"]}

Unsupported claims (exclude from report findings):
{state["unsupported_claims"]}

Research termination reason:
{reason}
"""

    answer = generate_response(prompt, stream=False, max_tokens=1536)

    return {
        "answer": answer,
        "termination_reason": reason
    }

def build_graph():

    builder = StateGraph(ResearchState)

    builder.add_node("planning", planning_node)
    builder.add_node("research", research_node)
    builder.add_node("context", context_node)
    builder.add_node("analysis", analysis_node)
    builder.add_node("verification", verification_node)
    builder.add_node("reflection", reflection_node)
    builder.add_node("generation", generation_node)

    builder.add_edge(START, "planning")

    builder.add_edge("planning", "research")
    builder.add_edge("research", "context")
    builder.add_edge("context", "analysis")
    builder.add_edge("analysis", "verification")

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

    builder.add_edge("generation", END)

    return builder.compile()

