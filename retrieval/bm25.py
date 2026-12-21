
import re

from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, documents: list[dict]):

        self.documents = documents

        tokenized_documents = [
            self.tokenize(doc["content"])
            for doc in documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

    @staticmethod
    def tokenize(text: str) -> list[str]:

        return re.findall(r"\b\w+\b", text.lower())

    def search(self, query: str, top_k: int = 5):

        tokens = self.tokenize(query)

        scores = self.bm25.get_scores(tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = []

        for index in ranked_indices:

            document = self.documents[index].copy()

            document["bm25_score"] = float(scores[index])

            results.append(document)

        return results
