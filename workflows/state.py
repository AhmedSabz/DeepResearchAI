
from typing import TypedDict


class ResearchState(TypedDict):
    question: str
    sources: list[dict]
    context: str
    answer: str
