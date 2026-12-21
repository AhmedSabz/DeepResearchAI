from functools import lru_cache

from core.config import DEVICE
from retrieval.chunking import chunk_text
from retrieval.embeddings import EmbeddingModel
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import Reranker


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

    documents = []

    for source in sources:

        chunks = chunk_text(source["content"])

        for chunk in chunks:

            documents.append({
                "id": len(documents),
                "title": source["title"],
                "url": source["url"],
                "content": chunk
            })

    if not documents:
        return []

    retriever = HybridRetriever(
        documents,
        get_embedding_model()
    )

    candidates = retriever.search(
        query=query,
        top_k=candidate_k,
        candidate_k=candidate_k
    )

    reranker = get_reranker()

    results = reranker.rerank(
        query=query,
        documents=candidates,
        top_k=top_k
    )

    return results