
import json
import random
from pathlib import Path

from training.dataset import (
    load_corpus,
    load_queries,
    load_qrels
)

from retrieval.bm25 import BM25Retriever
from retrieval.embeddings import EmbeddingModel
from retrieval.vector_store import VectorStore


OUTPUT_DIR = Path("data/processed")

SEED = 42
VALIDATION_RATIO = 0.1
HARD_NEGATIVES = 3
RANDOM_NEGATIVES = 1


def create_pairs(
    query_ids,
    corpus,
    queries,
    qrels,
    sparse,
    dense
):

    rng = random.Random(SEED)
    pairs = []
    corpus_ids = sorted(corpus)

    for index, query_id in enumerate(query_ids):

        query = queries[query_id]

        positive_ids = set(qrels[query_id])

        sparse_results = sparse.search(
            query, top_k=50
        )

        dense_results = dense.search(
            query, top_k=50
        )

        negative_ids = []
        seen = set(positive_ids)

        target = HARD_NEGATIVES * len(positive_ids)

        # Alternate between BM25 and FAISS candidates.
        for sparse_doc, dense_doc in zip(
            sparse_results, dense_results
        ):

            for document in [sparse_doc, dense_doc]:

                doc_id = document["id"]

                if doc_id not in seen:

                    negative_ids.append(doc_id)
                    seen.add(doc_id)

                if len(negative_ids) >= target:
                    break

            if len(negative_ids) >= target:
                break

        # Create positive training examples.
        for doc_id in sorted(positive_ids):

            pairs.append({
                "query_id": query_id,
                "document_id": doc_id,
                "query": query,
                "document": corpus[doc_id]["content"],
                "label": 1.0,
                "type": "positive"
            })

        # Create hard-negative examples.
        for doc_id in negative_ids:

            pairs.append({
                "query_id": query_id,
                "document_id": doc_id,
                "query": query,
                "document": corpus[doc_id]["content"],
                "label": 0.0,
                "type": "hard_negative"
            })

        # Add random negative examples.
        available = [
            doc_id for doc_id in corpus_ids
            if doc_id not in seen
        ]

        count = min(
            RANDOM_NEGATIVES * len(positive_ids),
            len(available)
        )

        for doc_id in rng.sample(available, count):

            pairs.append({
                "query_id": query_id,
                "document_id": doc_id,
                "query": query,
                "document": corpus[doc_id]["content"],
                "label": 0.0,
                "type": "random_negative"
            })

        if (index + 1) % 50 == 0:

            print(
                f"Processed {index + 1}/"
                f"{len(query_ids)} queries"
            )

    rng.shuffle(pairs)

    return pairs


def save_pairs(pairs, path):

    with open(path, "w", encoding="utf-8") as file:

        for pair in pairs:

            file.write(
                json.dumps(pair, ensure_ascii=False)
                + "\n"
            )


def print_statistics(name, pairs):

    positives = sum(
        pair["label"] == 1.0
        for pair in pairs
    )

    hard_negatives = sum(
        pair["type"] == "hard_negative"
        for pair in pairs
    )

    random_negatives = sum(
        pair["type"] == "random_negative"
        for pair in pairs
    )

    print(f"\n{name} statistics")
    print("Total pairs:", len(pairs))
    print("Positive pairs:", positives)
    print("Hard negatives:", hard_negatives)
    print("Random negatives:", random_negatives)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    corpus = load_corpus()
    queries = load_queries()

    train_qrels = load_qrels("train")
    test_qrels = load_qrels("test")

    query_ids = sorted(train_qrels)

    rng = random.Random(SEED)
    rng.shuffle(query_ids)

    validation_size = round(
        len(query_ids) * VALIDATION_RATIO
    )

    validation_ids = query_ids[:validation_size]
    train_ids = query_ids[validation_size:]

    assert not set(train_ids) & set(validation_ids)
    assert not set(train_ids) & set(test_qrels)
    assert not set(validation_ids) & set(test_qrels)

    print("Training queries:", len(train_ids))
    print("Validation queries:", len(validation_ids))

    documents = list(corpus.values())

    print("\nBuilding BM25 index...")

    sparse = BM25Retriever(documents)

    print("\nBuilding FAISS index...")

    embedding_model = EmbeddingModel()

    dense = VectorStore(embedding_model)
    dense.add_documents(documents)

    print("\nGenerating training pairs...")

    train_pairs = create_pairs(
        train_ids,
        corpus,
        queries,
        train_qrels,
        sparse,
        dense
    )

    print("\nGenerating validation pairs...")

    validation_pairs = create_pairs(
        validation_ids,
        corpus,
        queries,
        train_qrels,
        sparse,
        dense
    )

    save_pairs(
        train_pairs,
        OUTPUT_DIR / "train_pairs.jsonl"
    )

    save_pairs(
        validation_pairs,
        OUTPUT_DIR / "validation_pairs.jsonl"
    )

    with open(
        OUTPUT_DIR / "splits.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump({
            "seed": SEED,
            "train": train_ids,
            "validation": validation_ids,
            "test": sorted(test_qrels)
        }, file, indent=2)

    print_statistics("Training", train_pairs)

    print_statistics(
        "Validation",
        validation_pairs
    )

    print("\nTraining data preparation complete.")


if __name__ == "__main__":
    main()
