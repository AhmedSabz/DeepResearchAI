import os
import time

from functools import lru_cache
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient

from requests.exceptions import (
    ConnectionError,
    Timeout,
    HTTPError
)


load_dotenv()

SEARCH_TIMEOUT = 20

MAX_ATTEMPTS = 2

RETRY_DELAY = 2


@lru_cache(maxsize=1)
def get_client():

    api_key = os.getenv(
        "TAVILY_API_KEY"
    )

    if not api_key:

        raise ValueError(
            "TAVILY_API_KEY is missing"
        )

    return TavilyClient(
        api_key=api_key
    )


def is_retryable_error(error):

    if isinstance(
        error,
        (
            ConnectionError,
            Timeout,
            TimeoutError
        )
    ):

        return True

    if isinstance(error, HTTPError):

        response = error.response

        if response is not None:

            return (
                response.status_code >= 500
            )

    return False


def search_web(
    query: str,
    max_results: int = 3
) -> list[dict]:

    query = query.strip()

    if not query:
        return []

    if max_results <= 0:
        return []

    client = get_client()

    response = None

    for attempt in range(
        1,
        MAX_ATTEMPTS + 1
    ):

        try:

            print(
                f"[Search] Attempt "
                f"{attempt}/{MAX_ATTEMPTS}"
            )

            response = client.search(
                query=query,
                search_depth="basic",
                max_results=max_results,
                include_answer=False,
                include_raw_content=False,
                timeout=SEARCH_TIMEOUT
            )

            break

        except Exception as error:

            retryable = is_retryable_error(
                error
            )

            if (
                not retryable
                or attempt >= MAX_ATTEMPTS
            ):

                raise

            print(
                "[Search] Transient failure. "
                "Retrying..."
            )

            time.sleep(
                RETRY_DELAY * attempt
            )

    if not isinstance(response, dict):

        raise ValueError(
            "Invalid search API response."
        )

    raw_results = response.get(
        "results",
        []
    )

    if not isinstance(raw_results, list):

        raise ValueError(
            "Invalid search result format."
        )

    results = []

    for result in raw_results:

        if not isinstance(result, dict):
            continue

        url = result.get("url", "")

        content = result.get(
            "content",
            ""
        )

        if not isinstance(url, str):
            continue

        if not isinstance(content, str):
            continue

        if not url.strip():
            continue

        if not content.strip():
            continue

        try:

            parsed = urlparse(url)

            if (
                parsed.scheme
                not in {"http", "https"}
                or not parsed.hostname
            ):
                continue

        except ValueError:

            continue

        results.append({
            "title": (
                result.get("title")
                or url
            ),

            "url": url,

            "content": content,

            "score": result.get(
                "score",
                0.0
            )
        })

    return results[:max_results]