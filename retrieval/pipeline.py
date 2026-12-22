from functools import lru_cache

from core.config import DEVICE
from retrieval.chunking import chunk_text
from retrieval.embeddings import EmbeddingModel
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import Reranker

from retrieval.source_quality import (
    rank_by_source_quality,
    diversify_results
)


@lru_cache(maxsize=1)
def get_embedding_model():

    return EmbeddingModel(device=DEVICE)


@lru_cache(maxsize=1)
def get_reranker():

    return Reranker()


def retrieve_documents(
    query: str,
    sources: list[dict],
    top_k: int = 5,
    candidate_k: int = 15
):

    if top_k <= 0 or candidate_k <= 0:
        return []

    documents = []

    seen_passages = set()

    for source in sources:

        chunks = chunk_text(
            source["content"]
        )

        for chunk in chunks:

            key = (
                source["url"],
                chunk
            )

            if key in seen_passages:
                continue

            seen_passages.add(key)

            documents.append({
                "id": len(documents),
                "title": source["title"],
                "url": source["url"],
                "content": chunk
            })

    if not documents:
        return []

    candidate_k = min(
        candidate_k,
        len(documents)
    )

    retriever = HybridRetriever(
        documents,
        get_embedding_model()
    )

    candidates = retriever.search(
        query=query,
        top_k=candidate_k,
        candidate_k=candidate_k
    )

    if not candidates:
        return []

    reranker = get_reranker()

    # Rerank the entire candidate pool before
    # applying credibility and diversity scoring.
    reranked = reranker.rerank(
        query=query,
        documents=candidates,
        top_k=len(candidates)
    )

    quality_ranked = rank_by_source_quality(
        reranked,
        quality_weight=0.15
    )

    results = diversify_results(
        quality_ranked,
        top_k=top_k,
        max_per_domain=2
    )

    print("\n[Retrieval] Source quality results")

    for result in results:

        print(
            f"Relevance: "
            f"{result['rerank_score']:.4f} | "
            f"Quality: "
            f"{result['source_quality_score']:.2f} | "
            f"Combined: "
            f"{result['final_score']:.4f}"
        )

    return results