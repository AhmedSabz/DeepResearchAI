
import json

from core.llm import generate_response


def create_research_plan(
    question: str,
    max_queries: int = 3
) -> list[str]:

    if max_queries <= 0:
        return []

    prompt = f"""
You are a research planning agent.

Break the research question into a maximum of
{max_queries} focused web search queries.

Requirements:
- Cover different aspects of the question.
- Avoid duplicate queries.
- Make each query specific and searchable.
- Return only valid JSON.

Required JSON format:

{{
    "queries": [
        "first search query",
        "second search query",
        "third search query"
    ]
}}

Research question:
{question}
"""

    response = generate_response(
        prompt,
        stream=False,
        json_mode=True,
        max_tokens=256
    )

    try:

        plan = json.loads(response)

        queries = plan.get("queries", [])

        if not isinstance(queries, list):
            return [question]

        queries = [
            query.strip()
            for query in queries
            if isinstance(query, str) and query.strip()
        ]

        queries = list(dict.fromkeys(queries))

        return queries[:max_queries] or [question]

    except (json.JSONDecodeError, AttributeError):

        print("Invalid research plan. Using original question.")

        return [question]
