import json
import re

from unittest.mock import patch

from agents.verifier import (
    verify_claims,
    quotation_exists
)

from workflows.graph import build_grounded_report


SOURCES = [
    {
        "title": "GPU Computing",
        "url": "https://example.com/gpu",
        "content": (
            "GPUs accelerate matrix operations "
            "through parallel computation."
        )
    },
    {
        "title": "Tensor Cores",
        "url": "https://example.org/tensor",
        "content": (
            "Tensor Cores accelerate eligible "
            "matrix multiplication operations."
        )
    }
]

CONTEXT = """
Source [1]
Title: GPU Computing
URL: https://example.com/gpu
Content: GPUs accelerate matrix operations
through parallel computation.

Source [2]
Title: Tensor Cores
URL: https://example.org/tensor
Content: Tensor Cores accelerate eligible
matrix multiplication operations.
"""


def test_quotation_validation():

    assert quotation_exists(
        "GPUs accelerate matrix operations",
        SOURCES[0]["content"]
    ) is False

    assert quotation_exists(
        "GPUs accelerate matrix operations through parallel computation.",
        SOURCES[0]["content"]
    )

    assert not quotation_exists(
        "GPUs guarantee a 500x speedup.",
        SOURCES[0]["content"]
    )

    print("PASS: Quotation validation")


def test_supported_claim():

    response = {
        "supported": True,
        "evidence": [
            {
                "source_id": 1,
                "quotation": SOURCES[0]["content"]
            }
        ],
        "reason": "Direct evidence"
    }

    with patch(
        "agents.verifier.generate_response",
        return_value=json.dumps(response)
    ):

        result = verify_claims(
            claims=[SOURCES[0]["content"]],
            context=CONTEXT,
            source_count=2,
            sources=SOURCES
        )

    assert len(
        result["verified_claims"]
    ) == 1

    assert result["verification_score"] == 1.0

    assert (
        result["verified_claims"][0]["source_ids"]
        == [1]
    )

    print("PASS: Supported claim accepted")


def test_fabricated_quotation():

    response = {
        "supported": True,
        "evidence": [
            {
                "source_id": 1,
                "quotation": (
                    "GPUs guarantee a 500x speedup "
                    "for all deep learning applications."
                )
            }
        ]
    }

    with patch(
        "agents.verifier.generate_response",
        return_value=json.dumps(response)
    ):

        result = verify_claims(
            claims=[
                "GPUs guarantee a 500x speedup."
            ],
            context=CONTEXT,
            source_count=2,
            sources=SOURCES
        )

    assert not result["verified_claims"]

    assert result["verification_score"] == 0.0

    print("PASS: Fabricated quotation rejected")


def test_invalid_source():

    response = {
        "supported": True,
        "evidence": [
            {
                "source_id": 99,
                "quotation": SOURCES[0]["content"]
            }
        ]
    }

    with patch(
        "agents.verifier.generate_response",
        return_value=json.dumps(response)
    ):

        result = verify_claims(
            claims=[SOURCES[0]["content"]],
            context=CONTEXT,
            source_count=2,
            sources=SOURCES
        )

    assert not result["verified_claims"]

    assert result["verification_score"] == 0.0

    print("PASS: Invalid source rejected")


def test_malformed_verification():

    with patch(
        "agents.verifier.generate_response",
        return_value="invalid JSON"
    ):

        result = verify_claims(
            claims=[SOURCES[0]["content"]],
            context=CONTEXT,
            source_count=2,
            sources=SOURCES
        )

    assert not result["verified_claims"]

    assert result["verification_score"] == 0.0

    print("PASS: Malformed verification rejected")


def test_grounded_report():

    state = {
        "question": "How do GPUs accelerate AI?",
        "sources": SOURCES,
        "verified_claims": [
            {
                "claim": SOURCES[0]["content"],
                "source_ids": [1]
            },
            {
                "claim": SOURCES[1]["content"],
                "source_ids": [2]
            },
            {
                "claim": "Invalid citation example.",
                "source_ids": [99]
            }
        ],
        "unsupported_claims": [],
        "knowledge_gaps": [],
        "verification_score": 1.0,
        "research_round": 1,
        "max_rounds": 3,
        "previous_queries": [
            "GPU computing"
        ],
        "all_sources": SOURCES,
        "termination_reason": ""
    }

    report = build_grounded_report(state)

    citations = re.findall(
        r"\[(\d+)\]",
        report
    )

    assert citations == ["1", "2"]

    assert "[99]" not in report

    assert (
        f"{SOURCES[0]['content']} [1]"
        in report
    )

    assert (
        f"{SOURCES[1]['content']} [2]"
        in report
    )

    assert "Invalid citation example." not in report

    print("PASS: Deterministic report citations")

    print("\nGENERATED TEST REPORT\n")

    print(report)


def main():

    print(
        "\nDeepResearch AI - "
        "Citation Grounding Tests\n"
    )

    test_quotation_validation()

    test_supported_claim()

    test_fabricated_quotation()

    test_invalid_source()

    test_malformed_verification()

    test_grounded_report()

    print("\nALL CITATION GROUNDING TESTS PASSED")


if __name__ == "__main__":

    main()