from langchain_chroma import Chroma
from .document_loader import Load_pdf
from .text_split import split_documents
from .embeddings import Load_embedding_model
import shutil
from pathlib import Path
def create_vector_store():
  document = Load_pdf("data/papers")
  chunks = split_documents(document)
  print(f"Total chunks created: {len(chunks)}")
  ids = [
    f"chunk_{i:04d}"
    for i in range(len(chunks))]
  
  for doc, chunk_id in zip(chunks, ids):
    doc.metadata["chunk_id"] = chunk_id
  db_path = Path("database/chroma_db")
  if db_path.exists():
    shutil.rmtree(db_path)
  vector_store = Chroma.from_documents(
    documents = chunks,
    ids = ids,
    embedding = Load_embedding_model(),
    persist_directory = db_path,
    collection_name = "BCI_papers")

  return vector_store

if __name__ == "__main__":
  vector_store = create_vector_store()
  print("Vector store created successfully.")