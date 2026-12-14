
from ..core.retriever import load_vector_store

from .relevance_labels import relevance_labels


# ==========================================
# 1. Evaluation Questions
# ==========================================

evaluation_questions = [
    "What is a brain-computer interface (BCI)?",
    "What is motor imagery in BCI?",
    "What is the difference between P300 and SSVEP?",
    "What are the common EEG signal preprocessing methods?",
    "What are the main applications of brain-computer interfaces?",
    "What are the advantages of SSVEP-based BCI systems?",
    "What are the limitations of P300-based BCI systems?",
    "What is transfer learning in BCI?",
    "How is self-supervised learning used in BCI?",
    "What are the main challenges in EEG-based BCI systems?",
]


# ==========================================
# 2. Calculate Precision@K
# ==========================================

def calculate_precision_at_k(retrieved_ids, labels, k=5):

    top_k = retrieved_ids[:k]

    if len(top_k) != k:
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


# ==========================================
# 3. Calculate MRR@K
# ==========================================

def calculate_mrr_at_k(retrieved_ids, labels, k=5):

    top_k = retrieved_ids[:k]

    if len(top_k) != k:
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


# ==========================================
# 4. Evaluate Retriever
# ==========================================

def evaluate_retriever():

    vector_store = load_vector_store()

    precision_scores = []
    mrr_scores = []

    print("\n" + "=" * 60)
    print("BCI KNOWLEDGE ASSISTANT - RETRIEVER EVALUATION")
    print("=" * 60)

    for question_id, question in enumerate(
        evaluation_questions, start=1
    ):

        print("\n" + "-" * 60)
        print(f"Question {question_id}: {question}")
        print("-" * 60)

        # Retrieve Top-5 documents using MMR
        docs = vector_store.max_marginal_relevance_search(
            question,
            k=5,
            fetch_k=15
        )

        # Extract chunk IDs
        retrieved_ids = []

        for doc in docs:

            chunk_id = doc.metadata.get("chunk_id")

            if chunk_id is None:
                raise ValueError(
                    "A retrieved document has no chunk_id. "
                    "Check your Chroma metadata."
                )

            retrieved_ids.append(chunk_id)

        # Get relevance labels for this question
        if question_id not in relevance_labels:
            raise ValueError(
                f"No relevance labels for Question {question_id}"
            )

        labels = relevance_labels[question_id]

        # Calculate metrics
        precision = calculate_precision_at_k(
            retrieved_ids,
            labels,
            k=5
        )

        mrr = calculate_mrr_at_k(
            retrieved_ids,
            labels,
            k=5
        )

        precision_scores.append(precision)
        mrr_scores.append(mrr)

        # Print retrieved documents
        for rank, doc in enumerate(docs, start=1):

            print(f"\nDocument {rank}")
            print(f"ID: {doc.metadata.get('chunk_id')}")
            print(f"File: {doc.metadata.get('source')}")
            print(f"Page: {doc.metadata.get('page')}")

        print("\nRetrieved IDs:", retrieved_ids)

        print(f"Precision@5: {precision:.3f}")
        print(f"MRR@5: {mrr:.3f}")

    # ======================================
    # 5. Calculate Average Metrics
    # ======================================

    if not precision_scores:
        raise ValueError("No evaluation results were generated.")

    avg_precision = sum(precision_scores) / len(precision_scores)

    avg_mrr = sum(mrr_scores) / len(mrr_scores)

    print("\n" + "=" * 60)
    print("FINAL EVALUATION RESULTS")
    print("=" * 60)

    print(f"Total Questions: {len(evaluation_questions)}")

    print(f"Average Precision@5: {avg_precision:.3f}")

    print(f"Average MRR@5: {avg_mrr:.3f}")

    print("=" * 60)


# ==========================================
# 6. Main
# ==========================================

if __name__ == "__main__":

    evaluate_retriever()
