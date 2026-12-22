from unittest.mock import Mock, patch

from requests.exceptions import (
    ConnectionError
)

from tools.web_search import search_web

from agents.researcher import (
    normalize_url,
    execute_research_plan
)


MOCK_RESPONSE = {
    "results": [
        {
            "title": "PyTorch Documentation",
            "url": "https://pytorch.org/docs",
            "content": "PyTorch supports GPU training.",
            "score": 0.95
        }
    ]
}


def test_successful_search():

    client = Mock()

    client.search.return_value = MOCK_RESPONSE

    with patch(
        "tools.web_search.get_client",
        return_value=client
    ):

        results = search_web(
            "PyTorch"
        )

    assert len(results) == 1

    assert client.search.call_count == 1

    assert (
        client.search.call_args.kwargs["timeout"]
        == 20
    )

    print("PASS: Successful search")


def test_retry():

    client = Mock()

    client.search.side_effect = [
        ConnectionError("Connection failed"),
        MOCK_RESPONSE
    ]

    with patch(
        "tools.web_search.get_client",
        return_value=client
    ):

        with patch(
            "tools.web_search.time.sleep"
        ):

            results = search_web(
                "PyTorch"
            )

    assert len(results) == 1

    assert client.search.call_count == 2

    print("PASS: Retry after connection failure")


def test_retry_limit():

    client = Mock()

    client.search.side_effect = (
        ConnectionError(
            "Connection failed"
        )
    )

    with patch(
        "tools.web_search.get_client",
        return_value=client
    ):

        with patch(
            "tools.web_search.time.sleep"
        ):

            try:

                search_web("PyTorch")

            except ConnectionError:

                pass

            else:

                raise AssertionError(
                    "Expected connection failure"
                )

    assert client.search.call_count == 2

    print("PASS: Retry limit enforced")


def test_non_retryable_failure():

    client = Mock()

    client.search.side_effect = ValueError(
        "Invalid request"
    )

    with patch(
        "tools.web_search.get_client",
        return_value=client
    ):

        try:

            search_web("PyTorch")

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Expected ValueError"
            )

    assert client.search.call_count == 1

    print("PASS: Non-retryable failure")


def test_url_normalization():

    first = (
        "https://example.com/article"
        "?utm_source=test"
    )

    second = (
        "https://example.com/article"
    )

    assert normalize_url(first) == normalize_url(second)

    print("PASS: URL normalization")


def test_graceful_failure():

    responses = [
        ConnectionError(
            "Connection failed"
        ),

        MOCK_RESPONSE["results"]
    ]

    with patch(
        "agents.researcher.search_web",
        side_effect=responses
    ):

        sources = execute_research_plan([
            "First query",
            "Second query"
        ])

    assert len(sources) == 1

    print("PASS: Research continues after failed search")


def main():

    print(
        "\nDeepResearch AI - "
        "Search Reliability Tests\n"
    )

    test_successful_search()

    test_retry()

    test_retry_limit()

    test_non_retryable_failure()

    test_url_normalization()

    test_graceful_failure()

    print(
        "\nALL SEARCH RELIABILITY TESTS PASSED"
    )


if __name__ == "__main__":

    main()