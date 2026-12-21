
import csv
import json
from pathlib import Path


DATASET_DIR = Path("data/scifact")


def load_corpus():

    corpus = {}

    with open(
        DATASET_DIR / "corpus.jsonl",
        encoding="utf-8"
    ) as file:

        for line in file:

            document = json.loads(line)

            corpus[document["_id"]] = {
                "id": document["_id"],
                "title": document["title"],
                "content": (
                    document["title"]
                    + " "
                    + document["text"]
                ).strip()
            }

    return corpus


def load_queries():

    queries = {}

    with open(
        DATASET_DIR / "queries.jsonl",
        encoding="utf-8"
    ) as file:

        for line in file:

            query = json.loads(line)

            queries[query["_id"]] = query["text"]

    return queries


def load_qrels(split="train"):

    qrels = {}

    path = DATASET_DIR / "qrels" / f"{split}.tsv"

    with open(
        path,
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(
            file,
            delimiter="\t"
        )

        for row in reader:

            query_id = row["query-id"]
            document_id = row["corpus-id"]
            relevance = int(row["score"])

            if relevance > 0:

                qrels.setdefault(
                    query_id, {}
                )[document_id] = relevance

    return qrels


if __name__ == "__main__":

    corpus = load_corpus()
    queries = load_queries()

    train_qrels = load_qrels("train")
    test_qrels = load_qrels("test")

    print("Documents:", len(corpus))
    print("Total queries:", len(queries))
    print("Training queries:", len(train_qrels))
    print("Testing queries:", len(test_qrels))

    print(
        "Overlapping query IDs:",
        len(set(train_qrels) & set(test_qrels))
    )
