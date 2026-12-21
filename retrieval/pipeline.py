
from functools import lru_cache

from retrieval.chunking import chunk_text
from retrieval.embeddings import EmbeddingModel
from retrieval.hybrid import HybridRetriever


@lru_cache(maxsize=1)
def get_embedding_model():

    return EmbeddingModel()


def retrieve_documents(
    query: str,
    sources: list[dict],
    top_k: int = 5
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

    return retriever.search(
        query=query,
        top_k=top_k
    )
