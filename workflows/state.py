
from typing import TypedDict


class ResearchState(TypedDict):

    question: str

    research_queries: list[str]

    previous_queries: list[str]

    all_sources: list[dict]

    sources: list[dict]

    context: str

    claims: list[str]

    knowledge_gaps: list[str]

    verified_claims: list[dict]

    unsupported_claims: list[str]

    verification_score: float

    research_round: int

    max_rounds: int

    termination_reason: str

    answer: str
    
    new_passage_count: int
