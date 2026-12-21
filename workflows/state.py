
from typing import TypedDict


class ResearchState(TypedDict):

    question: str

    research_queries: list[str]

    sources: list[dict]

    context: str

    claims: list[str]

    knowledge_gaps: list[str]

    verified_claims: list[dict]

    unsupported_claims: list[str]

    verification_score: float

    answer: str
