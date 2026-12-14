"""
Hybrid retrieval for the BCI Knowledge Assistant.

Pipeline: dense (MMR) + sparse (BM25) candidates fused with
Reciprocal Rank Fusion (RRF), then re-ranked with a
cross-encoder and truncated to the final top-k.

All heavy objects (vector store, corpus, BM25 index,
reranker) are cached per process via lru_cache.
"""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from .config import (
    COLLECTION_NAME,
    DB_DIR,
    FETCH_K,
    RERANK_CANDIDATES,
    RERANKER_MODEL,
    RETRIEVAL_K,
    RRF_K,
    get_device,
)
from .embeddings import Load_embedding_model


@lru_cache(maxsize=1)
def load_vector_store():

    print("Loading Chroma vector store...")

    embedding = Load_embedding_model()

    vector_store = Chroma(
        embedding_function=embedding,
        persist_directory=str(DB_DIR),
        collection_name=COLLECTION_NAME
    )

    return vector_store


@lru_cache(maxsize=1)
def get_corpus_docs():
    """Rebuild the full Document list from the persisted store."""

    vector_store = load_vector_store()

    data = vector_store.get(include=["documents", "metadatas"])

    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(data["documents"], data["metadatas"])
    ]


@lru_cache(maxsize=1)
def get_bm25_retriever():
    """Sparse keyword retriever built over the whole corpus."""

    return BM25Retriever.from_documents(
        get_corpus_docs(),
        k=FETCH_K
    )


@lru_cache(maxsize=1)
def load_reranker():
    """Cross-encoder used to re-rank fused candidates."""

    print("Loading BGE reranker model...")

    return CrossEncoder(
        RERANKER_MODEL,
        device=get_device()
    )


def reciprocal_rank_fusion(result_lists, k=RRF_K):
    """Fuse ranked result lists into one ranking.

    Each document contributes 1 / (k + rank) per list.
    Documents are deduplicated by chunk_id.
    """

    scores = {}

    docs_by_key = {}

    for results in result_lists:

        for rank, doc in enumerate(results, start=1):

            key = doc.metadata.get("chunk_id") or doc.page_content

            docs_by_key[key] = doc

            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    ranked_keys = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [docs_by_key[key] for key in ranked_keys]


def rerank(question, docs, top_k=RETRIEVAL_K):
    """Score candidates with the cross-encoder, keep the best."""

    reranker = load_reranker()

    pairs = [
        (question, doc.page_content)
        for doc in docs
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(scores, docs),
        key=lambda pair: pair[0],
        reverse=True
    )

    return [doc for _, doc in ranked[:top_k]]


def retrieve(question, k=RETRIEVAL_K):
    """Full retrieval: hybrid search + rerank -> top-k documents."""

    vector_store = load_vector_store()

    dense_docs = vector_store.max_marginal_relevance_search(
        question,
        k=FETCH_K,
        fetch_k=FETCH_K * 2
    )

    bm25_docs = get_bm25_retriever().invoke(question)

    fused = reciprocal_rank_fusion([dense_docs, bm25_docs])

    candidates = fused[:RERANK_CANDIDATES]

    return rerank(question, candidates, top_k=k)


if __name__ == "__main__":

    from .utils import format_source

    question = "How does a brain-computer interface work?"

    docs = retrieve(question)

    for i, doc in enumerate(docs, 1):

        filename, page = format_source(doc)

        print(f"\nResult {i}")
        print("File:", filename)
        print("Page:", page)
        print("Length:", len(doc.page_content))
        print(doc.page_content[:300])
