
import math


def recall_at_k(retrieved, relevant, k):

    if not relevant or k <= 0:
        return 0.0

    retrieved = set(retrieved[:k])
    relevant = set(relevant)

    return len(retrieved & relevant) / len(relevant)


def precision_at_k(retrieved, relevant, k):

    if k <= 0:
        return 0.0

    retrieved = set(retrieved[:k])
    relevant = set(relevant)

    return len(retrieved & relevant) / k


def reciprocal_rank(retrieved, relevant):

    relevant = set(relevant)

    for rank, doc_id in enumerate(retrieved, start=1):

        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k):

    if not relevant or k <= 0:
        return 0.0

    relevant = set(relevant)

    dcg = 0.0
    seen = set()

    for rank, doc_id in enumerate(retrieved[:k], start=1):

        if doc_id in relevant and doc_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)

        seen.add(doc_id)

    ideal_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0
