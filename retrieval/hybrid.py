
from retrieval.bm25 import BM25Retriever
from retrieval.vector_store import VectorStore
from retrieval.embeddings import EmbeddingModel


class HybridRetriever:

    def __init__(
        self,
        documents: list[dict],
        embedding_model: EmbeddingModel
    ):

        self.documents = documents

        self.vector_store = VectorStore(embedding_model)

        self.vector_store.add_documents(documents)

        self.bm25 = (
            BM25Retriever(documents)
            if documents else None
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
        rrf_k: int = 60
    ):

        if not self.documents:
            return []

        dense_results = self.vector_store.search(
            query, candidate_k
        )

        sparse_results = self.bm25.search(
            query, candidate_k
        )

        scores = {}
        documents = {}

        for ranking in [dense_results, sparse_results]:

            for rank, document in enumerate(
                ranking, start=1
            ):

                doc_id = document["id"]

                documents[doc_id] = document

                scores[doc_id] = scores.get(
                    doc_id, 0
                ) + 1 / (rrf_k + rank)

        ranked_ids = sorted(
            scores,
            key=scores.get,
            reverse=True
        )[:top_k]

        results = []

        for doc_id in ranked_ids:

            document = documents[doc_id].copy()

            document["hybrid_score"] = scores[doc_id]

            results.append(document)

        return results
