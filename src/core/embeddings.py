
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings

from .config import EMBEDDING_MODEL, get_device


@lru_cache(maxsize=1)
def Load_embedding_model():
    print("Loading BGE embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": get_device()},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings

if __name__ == "__main__":
  embeddings = Load_embedding_model()
  texts = ["Hello world", "This is a test"]
  embedding_vectors = embeddings.embed_documents(texts)
  print(len(embedding_vectors[0]))

