
from functools import lru_cache

from langchain_chroma import Chroma
from .embeddings import Load_embedding_model


@lru_cache(maxsize=1)
def load_vector_store():

    print("Loading Chroma vector store...")

    embedding = Load_embedding_model()

    vector_store = Chroma(
        embedding_function=embedding,
        persist_directory="database/chroma_db",
        collection_name="BCI_papers"
    )

    return vector_store


if __name__ == "__main__":

    vector_store = load_vector_store()

    question = "How does a brain-computer interface work?"

    result = vector_store.similarity_search(
        question,
        k=3
    )

    for i, doc in enumerate(result):

        print(f"\nResult {i + 1}")
        print("Source:", doc.metadata["source"])
        print("Page:", doc.metadata["page"] + 1)
        print("Length:", len(doc.page_content))
        print(doc.page_content[:300])
