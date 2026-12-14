from langchain_chroma import Chroma
from .document_loader import Load_pdf
from .text_split import split_documents
from .embeddings import Load_embedding_model
from .config import DB_DIR, PAPERS_DIR, COLLECTION_NAME
import shutil
def create_vector_store():
  document = Load_pdf(str(PAPERS_DIR))
  chunks = split_documents(document)
  print(f"Total chunks created: {len(chunks)}")
  ids = [
    f"chunk_{i:04d}"
    for i in range(len(chunks))]

  for doc, chunk_id in zip(chunks, ids):
    doc.metadata["chunk_id"] = chunk_id
  db_path = DB_DIR
  if db_path.exists():
    shutil.rmtree(db_path)
  vector_store = Chroma.from_documents(
    documents = chunks,
    ids = ids,
    embedding = Load_embedding_model(),
    persist_directory = str(db_path),
    collection_name = COLLECTION_NAME)

  return vector_store

if __name__ == "__main__":
  vector_store = create_vector_store()
  print("Vector store created successfully.")