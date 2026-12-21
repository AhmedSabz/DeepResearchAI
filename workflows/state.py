
from typing import TypedDict


class ResearchState(TypedDict):

    question: str

    research_queries: list[str]

    sources: list[dict]

    context: str

    answer: str
