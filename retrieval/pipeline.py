
from retrieval.chunking import chunk_text
from retrieval.embeddings import EmbeddingModel
from retrieval.vector_store import VectorStore


embedding_model = EmbeddingModel()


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
                "title": source["title"],
                "url": source["url"],
                "content": chunk
            })

    store = VectorStore(embedding_model)

    store.add_documents(documents)

    return store.search(query, top_k)
