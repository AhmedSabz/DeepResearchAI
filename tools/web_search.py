
import os

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    raise ValueError("TAVILY_API_KEY is missing")

client = TavilyClient(api_key=api_key)


def search_web(query: str, max_results: int = 3) -> list[dict]:

    response = client.search(
        query=query,
        search_depth="basic",
        max_results=max_results,
        include_answer=False
    )

    results = []

    for result in response["results"]:
        results.append({
            "title": result["title"],
            "url": result["url"],
            "content": result["content"],
            "score": result["score"]
        })

    return results
