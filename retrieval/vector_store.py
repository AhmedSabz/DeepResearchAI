
import faiss
import numpy as np

from retrieval.embeddings import EmbeddingModel


class VectorStore:

    def __init__(self, embedding_model: EmbeddingModel):

        self.embedding_model = embedding_model
        self.dimension = 384

        self.index = faiss.IndexFlatIP(self.dimension)

        self.documents = []

    def add_documents(self, documents: list[dict]):

        if not documents:
            return

        texts = [doc["content"] for doc in documents]

        embeddings = self.embedding_model.encode(texts)

        embeddings = np.ascontiguousarray(
            embeddings, dtype=np.float32
        )

        self.index.add(embeddings)

        self.documents.extend(documents)

    def search(self, query: str, top_k: int = 3):

        if self.index.ntotal == 0 or top_k <= 0:
            return []

        query_embedding = self.embedding_model.encode(
            [query]
        )

        query_embedding = np.ascontiguousarray(
            query_embedding, dtype=np.float32
        )

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index < 0:
                continue

            document = self.documents[index].copy()
            document["similarity_score"] = float(score)

            results.append(document)

        return results
