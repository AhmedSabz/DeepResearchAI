from urllib.parse import urlparse


PRIMARY_DOMAINS = {
    "pytorch.org",
    "nvidia.com",
    "tensorflow.org",
    "huggingface.co",
    "python.org",
    "docs.python.org",
    "openai.com",
    "anthropic.com",
    "research.google",
    "research.microsoft.com"
}

ACADEMIC_DOMAINS = {
    "arxiv.org",
    "acm.org",
    "ieee.org",
    "nature.com",
    "science.org",
    "springer.com",
    "sciencedirect.com",
    "aclweb.org",
    "openreview.net",
    "jmlr.org",
    "usenix.org"
}

LOW_PRIORITY_DOMAINS = {
    "quora.com",
    "medium.com",
    "prezi.com",
    "scribd.com",
    "baidu.com",
    "grokipedia.com"
}


def get_domain(url):

    try:

        hostname = urlparse(url).hostname

        if not hostname:
            return ""

        return hostname.lower().removeprefix("www.")

    except (ValueError, TypeError):

        return ""


def matches_domain(domain, allowed_domains):

    return any(
        domain == allowed
        or domain.endswith("." + allowed)
        for allowed in allowed_domains
    )


def source_quality_score(url):

    domain = get_domain(url)

    if not domain:
        return 0.0

    if matches_domain(domain, PRIMARY_DOMAINS):
        return 1.0

    if matches_domain(domain, ACADEMIC_DOMAINS):
        return 0.9

    if domain.endswith(".edu"):
        return 0.9

    if domain.endswith(".gov"):
        return 0.9

    if matches_domain(domain, LOW_PRIORITY_DOMAINS):
        return 0.3

    if matches_domain(domain, {"github.com"}):
        return 0.6

    # Neutral score for unknown websites.
    return 0.5


def rank_by_source_quality(
    documents,
    quality_weight=0.15
):

    if not documents:
        return []

    if not 0 <= quality_weight <= 1:
        raise ValueError(
            "quality_weight must be between 0 and 1"
        )

    scores = [
        float(doc["rerank_score"])
        for doc in documents
    ]

    minimum = min(scores)
    maximum = max(scores)

    score_range = maximum - minimum

    ranked = []

    for document in documents:

        rerank_score = float(
            document["rerank_score"]
        )

        normalized_relevance = (
            (rerank_score - minimum) / score_range
            if score_range > 0
            else 1.0
        )

        quality = source_quality_score(
            document["url"]
        )

        final_score = (
            (1 - quality_weight)
            * normalized_relevance

            + quality_weight
            * quality
        )

        ranked.append({
            **document,

            "normalized_relevance":
                normalized_relevance,

            "source_quality_score":
                quality,

            "final_score":
                final_score
        })

    return sorted(
        ranked,
        key=lambda doc: doc["final_score"],
        reverse=True
    )


def diversify_results(
    documents,
    top_k=5,
    max_per_domain=2
):

    if top_k <= 0:
        return []

    if max_per_domain <= 0:
        raise ValueError(
            "max_per_domain must be positive"
        )

    selected = []

    domain_counts = {}

    seen_passages = set()

    for document in documents:

        domain = get_domain(
            document["url"]
        )

        key = (
            document["url"],
            document["content"]
        )

        if key in seen_passages:
            continue

        if (
            domain_counts.get(domain, 0)
            >= max_per_domain
        ):
            continue

        selected.append(document)

        seen_passages.add(key)

        domain_counts[domain] = (
            domain_counts.get(domain, 0) + 1
        )

        if len(selected) >= top_k:
            break

    return selected