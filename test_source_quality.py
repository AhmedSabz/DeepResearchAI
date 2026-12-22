from retrieval.source_quality import (
    get_domain,
    source_quality_score,
    rank_by_source_quality,
    diversify_results
)


def test_domain_extraction():

    assert get_domain(
        "https://www.nvidia.com/test"
    ) == "nvidia.com"

    assert get_domain(
        "https://docs.pytorch.org/test"
    ) == "docs.pytorch.org"

    print("PASS: Domain extraction")


def test_source_quality():

    assert source_quality_score(
        "https://pytorch.org/docs"
    ) == 1.0

    assert source_quality_score(
        "https://arxiv.org/abs/1234"
    ) == 0.9

    assert source_quality_score(
        "https://www.mit.edu"
    ) == 0.9

    assert source_quality_score(
        "https://example.com"
    ) == 0.5

    assert source_quality_score(
        "https://prezi.com"
    ) == 0.3

    # Prevent lookalike domain matching.
    assert source_quality_score(
        "https://fakepytorch.org"
    ) != 1.0

    assert source_quality_score(
        "https://pytorch.org.example.com"
    ) != 1.0

    print("PASS: Source quality scoring")


def test_quality_ranking():

    documents = [
        {
            "id": 1,
            "url": "https://example.com",
            "content": "Test passage A",
            "rerank_score": 2.0
        },
        {
            "id": 2,
            "url": "https://pytorch.org/docs",
            "content": "Test passage B",
            "rerank_score": 2.0
        }
    ]

    results = rank_by_source_quality(
        documents
    )

    assert results[0]["id"] == 2

    print("PASS: Credibility-aware ranking")


def test_relevance_preservation():

    documents = [
        {
            "id": 1,
            "url": "https://example.com",
            "content": "Highly relevant passage",
            "rerank_score": 8.0
        },
        {
            "id": 2,
            "url": "https://pytorch.org/docs",
            "content": "Irrelevant passage",
            "rerank_score": -5.0
        }
    ]

    results = rank_by_source_quality(
        documents
    )

    assert results[0]["id"] == 1

    print("PASS: Relevance remains dominant")


def test_diversification():

    documents = [
        {
            "id": i,
            "url": f"https://example.com/{i}",
            "content": f"Passage {i}",
            "rerank_score": 10 - i
        }
        for i in range(5)
    ]

    documents.append({
        "id": 5,
        "url": "https://pytorch.org/docs",
        "content": "PyTorch passage",
        "rerank_score": 3.0
    })

    results = diversify_results(
        documents,
        top_k=5,
        max_per_domain=2
    )

    example_count = sum(
        get_domain(doc["url"])
        == "example.com"
        for doc in results
    )

    assert example_count == 2

    assert len(results) == 3

    print("PASS: Domain diversification")


def test_duplicate_passages():

    document = {
        "id": 1,
        "url": "https://example.com",
        "content": "Same passage",
        "rerank_score": 1.0
    }

    results = diversify_results(
        [document, document.copy()]
    )

    assert len(results) == 1

    print("PASS: Duplicate passage removal")


def main():

    print(
        "\nDeepResearch AI - "
        "Source Quality Tests\n"
    )

    test_domain_extraction()

    test_source_quality()

    test_quality_ranking()

    test_relevance_preservation()

    test_diversification()

    test_duplicate_passages()

    print(
        "\nALL SOURCE QUALITY TESTS PASSED"
    )


if __name__ == "__main__":

    main()