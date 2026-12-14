
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings


@lru_cache(maxsize=1)
def Load_embedding_model():
    print("Loading BGE embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings

if __name__ == "__main__":
  embeddings = Load_embedding_model()
  texts = ["Hello world", "This is a test"]
  embedding_vectors = embeddings.embed_documents(texts)
  print(len(embedding_vectors[0]))

