
import json
import time
from pathlib import Path
from statistics import mean

import torch

from training.dataset import (
    load_corpus,
    load_queries,
    load_qrels
)

from evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    ndcg_at_k
)

from retrieval.embeddings import EmbeddingModel
from retrieval.vector_store import VectorStore
from retrieval.bm25 import BM25Retriever
from retrieval.reranker import Reranker


DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

TOP_K = 10
CANDIDATE_K = 50
RRF_K = 60

PRETRAINED_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

FINETUNED_MODEL = (
    "models/finetuned-reranker"
)

RESULTS_DIR = Path("evaluation/results")


def synchronize():

    if DEVICE == "cuda":
        torch.cuda.synchronize()


def hybrid_search(query, sparse, dense, corpus):

    sparse_results = sparse.search(
        query, top_k=CANDIDATE_K
    )

    dense_results = dense.search(
        query, top_k=CANDIDATE_K
    )

    scores = {}

    for results in [sparse_results, dense_results]:

        for rank, document in enumerate(
            results, start=1
        ):

            doc_id = document["id"]

            scores[doc_id] = (
                scores.get(doc_id, 0.0)
                + 1.0 / (RRF_K + rank)
            )

    ranked_ids = sorted(
        scores,
        key=lambda doc_id: (-scores[doc_id], doc_id)
    )

    results = []

    for doc_id in ranked_ids[:CANDIDATE_K]:

        document = corpus[doc_id].copy()

        document["hybrid_score"] = scores[doc_id]

        results.append(document)

    return results


def evaluate_system(
    name,
    search_function,
    queries,
    qrels
):

    metrics = {
        "recall@5": [],
        "recall@10": [],
        "precision@10": [],
        "mrr@10": [],
        "ndcg@10": [],
        "latency_ms": []
    }

    query_ids = sorted(qrels)

    # Warm-up inference.
    search_function(queries[query_ids[0]])

    synchronize()

    print(f"\nEvaluating {name}...")

    for index, query_id in enumerate(query_ids):

        query = queries[query_id]

        relevant = set(qrels[query_id])

        synchronize()

        start = time.perf_counter()

        results = search_function(query)

        synchronize()

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        retrieved = [
            document["id"]
            for document in results
        ]

        metrics["recall@5"].append(
            recall_at_k(retrieved, relevant, 5)
        )

        metrics["recall@10"].append(
            recall_at_k(retrieved, relevant, 10)
        )

        metrics["precision@10"].append(
            precision_at_k(retrieved, relevant, 10)
        )

        metrics["mrr@10"].append(
            reciprocal_rank(
                retrieved[:10], relevant
            )
        )

        metrics["ndcg@10"].append(
            ndcg_at_k(retrieved, relevant, 10)
        )

        metrics["latency_ms"].append(elapsed)

        if (index + 1) % 25 == 0:

            print(
                f"Completed {index + 1}/"
                f"{len(query_ids)} queries",
                flush=True
            )

    return {
        "system": name,
        **{
            metric: mean(values)
            for metric, values in metrics.items()
        }
    }


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not Path(FINETUNED_MODEL).exists():

        raise FileNotFoundError(
            "Fine-tuned checkpoint not found."
        )

    print("Device:", DEVICE)

    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    corpus = load_corpus()
    queries = load_queries()
    test_qrels = load_qrels("test")

    documents = list(corpus.values())

    print("Corpus size:", len(documents))
    print("Test queries:", len(test_qrels))

    print("\nBuilding BM25 index...")

    sparse = BM25Retriever(documents)

    print("Building FAISS index...")

    embedding_model = EmbeddingModel(
        device=DEVICE
    )

    dense = VectorStore(embedding_model)

    dense.add_documents(documents)

    print("Loading pretrained reranker...")

    pretrained = Reranker(
        model_name=PRETRAINED_MODEL,
        device=DEVICE
    )

    print("Loading fine-tuned reranker...")

    finetuned = Reranker(
        model_name=FINETUNED_MODEL,
        device=DEVICE
    )

    def retrieve_candidates(query):

        return hybrid_search(
            query,
            sparse,
            dense,
            corpus
        )

    def pretrained_search(query):

        candidates = retrieve_candidates(query)

        return pretrained.rerank(
            query,
            candidates,
            top_k=TOP_K
        )

    def finetuned_search(query):

        candidates = retrieve_candidates(query)

        return finetuned.rerank(
            query,
            candidates,
            top_k=TOP_K
        )

    systems = {

        "BM25": lambda q: sparse.search(
            q, top_k=TOP_K
        ),

        "FAISS": lambda q: dense.search(
            q, top_k=TOP_K
        ),

        "Hybrid RRF": lambda q: (
            retrieve_candidates(q)[:TOP_K]
        ),

        "Hybrid + Pretrained": pretrained_search,

        "Hybrid + Fine-tuned": finetuned_search
    }

    results = []

    for name, search_function in systems.items():

        result = evaluate_system(
            name,
            search_function,
            queries,
            test_qrels
        )

        results.append(result)

        with open(
            RESULTS_DIR / "scifact_benchmark.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(results, file, indent=4)

    print("\nSCIFACT BENCHMARK RESULTS\n")

    for result in results:

        print(result["system"])

        for metric, value in result.items():

            if metric != "system":

                print(f"  {metric}: {value:.4f}")

        print()

    print("Benchmark results saved.")


if __name__ == "__main__":
    main()
