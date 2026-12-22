import json

from unittest.mock import patch

from agents.planner import create_research_plan


def test_valid_plan():

    response = {
        "queries": [
            "PyTorch data parallelism documentation",
            "NVIDIA tensor parallelism",
            "Pipeline parallelism research paper"
        ]
    }

    with patch(
        "agents.planner.generate_response",
        return_value=json.dumps(response)
    ):

        queries = create_research_plan(
            "Compare distributed training strategies"
        )

    assert len(queries) == 3

    print("PASS: Valid research plan")


def test_duplicate_queries():

    response = {
        "queries": [
            "Tensor parallelism",
            "tensor parallelism",
            "Tensor parallelism?",
            "Pipeline parallelism"
        ]
    }

    with patch(
        "agents.planner.generate_response",
        return_value=json.dumps(response)
    ):

        queries = create_research_plan(
            "Compare parallelism techniques"
        )

    assert len(queries) == 2

    print("PASS: Duplicate query removal")


def test_query_limit():

    response = {
        "queries": [
            "First query",
            "Second query",
            "Third query",
            "Fourth query"
        ]
    }

    with patch(
        "agents.planner.generate_response",
        return_value=json.dumps(response)
    ):

        queries = create_research_plan(
            "Research question",
            max_queries=3
        )

    assert len(queries) == 3

    print("PASS: Query limit enforced")


def test_invalid_json():

    question = "How does RAG work?"

    with patch(
        "agents.planner.generate_response",
        return_value="Invalid JSON"
    ):

        queries = create_research_plan(
            question
        )

    assert queries == [question]

    print("PASS: Invalid JSON fallback")


def test_empty_plan():

    question = "How does CUDA work?"

    response = {
        "queries": []
    }

    with patch(
        "agents.planner.generate_response",
        return_value=json.dumps(response)
    ):

        queries = create_research_plan(
            question
        )

    assert queries == [question]

    print("PASS: Empty plan fallback")


def test_empty_question():

    queries = create_research_plan("")

    assert queries == []

    print("PASS: Empty question handling")


def test_invalid_query_entries():

    response = {
        "queries": [
            None,
            123,
            "",
            "   ",
            "Valid query"
        ]
    }

    with patch(
        "agents.planner.generate_response",
        return_value=json.dumps(response)
    ):

        queries = create_research_plan(
            "Research question"
        )

    assert queries == ["Valid query"]

    print("PASS: Invalid query filtering")


def main():

    print(
        "\nDeepResearch AI - Planner Tests\n"
    )

    test_valid_plan()

    test_duplicate_queries()

    test_query_limit()

    test_invalid_json()

    test_empty_plan()

    test_empty_question()

    test_invalid_query_entries()

    print(
        "\nALL PLANNER TESTS PASSED"
    )


if __name__ == "__main__":

    main()