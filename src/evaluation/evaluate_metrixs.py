
from .relevance_labels import relevance_labels


def calculate_precision_at_k(retrieved_ids, labels, k=5):
    """
    Calculate Precision@K.
    """

    top_k = retrieved_ids[:k]

    if len(top_k) < k:
        raise ValueError(
            f"Expected {k} retrieved chunks, "
            f"but got {len(top_k)}."
        )

    missing_ids = [
        chunk_id
        for chunk_id in top_k
        if chunk_id not in labels
    ]

    if missing_ids:
        raise ValueError(
            f"Missing relevance labels: {missing_ids}"
        )

    relevant_count = sum(
        labels[chunk_id]
        for chunk_id in top_k
    )

    return relevant_count / k


def calculate_mrr_at_k(retrieved_ids, labels, k=5):
    """
    Calculate Mean Reciprocal Rank at K
    for one question.
    """

    top_k = retrieved_ids[:k]

    if len(top_k) < k:
        raise ValueError(
            f"Expected {k} retrieved chunks, "
            f"but got {len(top_k)}."
        )

    missing_ids = [
        chunk_id
        for chunk_id in top_k
        if chunk_id not in labels
    ]

    if missing_ids:
        raise ValueError(
            f"Missing relevance labels: {missing_ids}"
        )

    for rank, chunk_id in enumerate(top_k, start=1):
        if labels[chunk_id] == 1:
            return 1 / rank

    return 0.0



if __name__ == "__main__":
    evaluate_metrics()
