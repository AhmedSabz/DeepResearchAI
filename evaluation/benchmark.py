
import time
from statistics import mean

from evaluation.dataset import DOCUMENTS, QUERIES

from evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    ndcg_at_k
)

from retrieval.embeddings import EmbeddingModel
from retrieval.vector_store import VectorStore
from retrieval.bm25 import BM25Retriever
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import Reranker


K = 5
CANDIDATE_K = 10


def evaluate(name, search_function):

    recalls = []
    precisions = []
    reciprocal_ranks = []
    ndcgs = []
    latencies = []

    # Warm up the model before measuring latency.
    search_function(QUERIES[0]["query"])

    for item in QUERIES:

        query = item["query"]
        relevant = item["relevant"]

        start = time.perf_counter()

        results = search_function(query)

        elapsed = time.perf_counter() - start

        retrieved = [doc["id"] for doc in results]

        recalls.append(
            recall_at_k(retrieved, relevant, K)
        )

        precisions.append(
            precision_at_k(retrieved, relevant, K)
        )

        reciprocal_ranks.append(
            reciprocal_rank(retrieved[:K], relevant)
        )

        ndcgs.append(
            ndcg_at_k(retrieved, relevant, K)
        )

        latencies.append(elapsed)

    return {
        "model": name,
        "recall": mean(recalls),
        "precision": mean(precisions),
        "mrr": mean(reciprocal_ranks),
        "ndcg": mean(ndcgs),
        "latency_ms": mean(latencies) * 1000
    }


def main():

    print("Loading retrieval models...")

    embedding_model = EmbeddingModel()

    dense = VectorStore(embedding_model)
    dense.add_documents(DOCUMENTS)

    sparse = BM25Retriever(DOCUMENTS)

    hybrid = HybridRetriever(
        DOCUMENTS,
        embedding_model
    )

    reranker = Reranker()

    def reranked_search(query):

        candidates = hybrid.search(
            query,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

        return reranker.rerank(
            query,
            candidates,
            top_k=K
        )

    systems = {
        "BM25": lambda q: sparse.search(q, K),

        "FAISS": lambda q: dense.search(q, K),

        "Hybrid RRF": lambda q: hybrid.search(
            q, top_k=K, candidate_k=CANDIDATE_K
        ),

        "Hybrid + Reranker": reranked_search
    }

    results = []

    for name, search_function in systems.items():

        print(f"Evaluating {name}...")

        result = evaluate(name, search_function)

        results.append(result)

    print("\nBENCHMARK RESULTS\n")

    print(
        f"{'System':<22}"
        f"{'Recall':>10}"
        f"{'Precision':>12}"
        f"{'MRR@5':>10}"
        f"{'NDCG':>10}"
        f"{'ms':>12}"
    )

    for result in results:

        print(
            f"{result['model']:<22}"
            f"{result['recall']:>10.4f}"
            f"{result['precision']:>12.4f}"
            f"{result['mrr']:>10.4f}"
            f"{result['ndcg']:>10.4f}"
            f"{result['latency_ms']:>12.2f}"
        )


if __name__ == "__main__":
    main()
