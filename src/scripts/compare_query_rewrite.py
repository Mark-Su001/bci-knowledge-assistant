
from src.core.query_rewrite import rewrite_query
from src.core.rag_pipeline import get_rag_chain


def compare_retrieval(question):

    vector_store, chain, llm = get_rag_chain()

    # Step 1: Rewrite the original query
    rewritten_question = rewrite_query(question, llm)

    # Step 2: Retrieve using original query
    original_docs = vector_store.max_marginal_relevance_search(
        question,
        k=5,
        fetch_k=10
    )

    # Step 3: Retrieve using rewritten query
    rewritten_docs = vector_store.max_marginal_relevance_search(
        rewritten_question,
        k=5,
        fetch_k=10
    )

    print("\nOriginal Query:")
    print(question)

    print("\nRewritten Query:")
    print(rewritten_question)

    print("\n" + "=" * 60)
    print("ORIGINAL QUERY RETRIEVAL")
    print("=" * 60)

    for i, doc in enumerate(original_docs, 1):

        print(f"\nDocument {i}")
        print("Chunk ID:", doc.metadata.get("chunk_id"))
        print("Content:", doc.page_content[:300])

    print("\n" + "=" * 60)
    print("REWRITTEN QUERY RETRIEVAL")
    print("=" * 60)

    for i, doc in enumerate(rewritten_docs, 1):

        print(f"\nDocument {i}")
        print("Chunk ID:", doc.metadata.get("chunk_id"))
        print("Content:", doc.page_content[:300])


if __name__ == "__main__":

    question = "Why is P300 slow?"

    compare_retrieval(question)
