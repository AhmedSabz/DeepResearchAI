from urllib.parse import (
    urlsplit,
    urlunsplit,
    parse_qsl,
    urlencode
)

from tools.web_search import search_web


TRACKING_PARAMETERS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid"
}


def normalize_url(url):

    try:

        parsed = urlsplit(url)

        parameters = [
            (key, value)
            for key, value in parse_qsl(
                parsed.query,
                keep_blank_values=True
            )
            if not key.lower().startswith(
                "utm_"
            )
            and key.lower()
            not in TRACKING_PARAMETERS
        ]

        return urlunsplit((
            parsed.scheme.lower(),

            parsed.netloc.lower(),

            parsed.path or "/",

            urlencode(parameters),

            ""
        ))

    except (ValueError, TypeError):

        return url


def normalize_query(query):

    return " ".join(
        query.lower().split()
    )


def execute_research_plan(
    queries: list[str],
    max_results_per_query: int = 3
) -> list[dict]:

    sources = []

    seen_urls = set()

    seen_queries = set()

    successful_queries = 0

    failed_queries = 0

    for query in queries:

        if not isinstance(query, str):
            continue

        query = query.strip()

        normalized_query = normalize_query(
            query
        )

        if (
            not normalized_query
            or normalized_query in seen_queries
        ):

            continue

        seen_queries.add(
            normalized_query
        )

        print(
            f"\nSearching: {query}"
        )

        try:

            results = search_web(
                query,
                max_results=max_results_per_query
            )

            successful_queries += 1

        except Exception as error:

            failed_queries += 1

            print(
                f"[Search Failed] "
                f"{type(error).__name__}"
            )

            continue

        for result in results:

            url = normalize_url(
                result["url"]
            )

            if url in seen_urls:
                continue

            seen_urls.add(url)

            source = result.copy()

            source["url"] = url

            source["search_query"] = query

            sources.append(source)

    print("\n[Research Summary]")

    print(
        f"Successful queries: "
        f"{successful_queries}"
    )

    print(
        f"Failed queries: "
        f"{failed_queries}"
    )

    print(
        f"Unique sources collected: "
        f"{len(sources)}"
    )

    return sources