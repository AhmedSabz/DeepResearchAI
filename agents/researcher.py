
from tools.web_search import search_web


def execute_research_plan(
    queries: list[str],
    max_results_per_query: int = 3
) -> list[dict]:

    sources = []
    seen_urls = set()

    for query in queries:

        print(f"\nSearching: {query}")

        try:

            results = search_web(
                query,
                max_results=max_results_per_query
            )

        except Exception as error:

            print(f"Search failed: {error}")
            continue

        for result in results:

            url = result["url"]

            if url in seen_urls:
                continue

            seen_urls.add(url)

            source = result.copy()

            source["search_query"] = query

            sources.append(source)

    print(f"\nCollected {len(sources)} unique sources.")

    return sources
