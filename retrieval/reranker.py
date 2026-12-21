
from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
        device="cpu",
        max_length=256
    ):

        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length
        )

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 5
    ) -> list[dict]:

        if not documents or top_k <= 0:
            return []

        pairs = [
            (query, doc["content"])
            for doc in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )

        results = []

        for document, score in zip(documents, scores):

            result = document.copy()

            result["rerank_score"] = float(score)

            results.append(result)

        results.sort(
            key=lambda doc: doc["rerank_score"],
            reverse=True
        )

        return results[:top_k]
