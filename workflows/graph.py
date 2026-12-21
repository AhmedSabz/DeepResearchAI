
from langgraph.graph import StateGraph, START, END
from retrieval.pipeline import retrieve_documents
from workflows.state import ResearchState
from tools.web_search import search_web
from core.llm import generate_response
from agents.planner import create_research_plan
from agents.researcher import execute_research_plan
from agents.analyzer import analyze_evidence
from agents.verifier import verify_claims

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

def research_node(state: ResearchState):

    print("\n[Research Agent] Executing research plan...")

    sources = execute_research_plan(
        state["research_queries"]
    )

    return {"sources": sources}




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

    print("\n[Retrieval Node] Performing hybrid retrieval and reranking...")

    results = retrieve_documents(
        query=state["question"],
        sources=state["sources"],
        top_k=5,
        candidate_k=15
    )

    context = ""

    for i, source in enumerate(results, start=1):

        print(
            f"Retrieved: {source['title']} "
            f"| Hybrid: {source['hybrid_score']:.4f} "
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

    if not state["verified_claims"]:

        answer = (
            "Insufficient verified evidence to "
            "generate a reliable research report."
        )

        print(answer)

        return {"answer": answer}

    verified_context = ""

    for item in state["verified_claims"]:

        citations = " ".join(
            f"[{sid}]"
            for sid in item["source_ids"]
        )

        verified_context += (
            f"{item['claim']} {citations}\n"
        )

    prompt = f"""
You are a research report writing agent.

Generate a structured research report using
only the supported findings below.

Requirements:
- Include an introduction and key findings.
- Preserve the provided citation numbers.
- Do not introduce new factual claims.
- Acknowledge missing information.
- Keep the report concise.

Research question:
{state["question"]}

Supported findings:
{verified_context}

Knowledge gaps:
{state["knowledge_gaps"]}
"""

    answer = generate_response(prompt)

    return {"answer": answer}



def build_graph():

    builder = StateGraph(ResearchState)

    builder.add_node("planning", planning_node)
    builder.add_node("research", research_node)
    builder.add_node("context", context_node)
    builder.add_node("analysis", analysis_node)
    builder.add_node("verification", verification_node)
    builder.add_node("generation", generation_node)

    builder.add_edge(START, "planning")
    builder.add_edge("planning", "research")
    builder.add_edge("research", "context")
    builder.add_edge("context", "analysis")
    builder.add_edge("analysis", "verification")
    builder.add_edge("verification", "generation")
    builder.add_edge("generation", END)

    return builder.compile()
