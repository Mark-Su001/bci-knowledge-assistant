from .document_loader import Load_pdf, filter_references
from langchain_text_splitters import RecursiveCharacterTextSplitter
import random
from .text_clean import clean_text

def split_documents(documents):
  text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 800,
    chunk_overlap = 150,
    separators=[
      "\n\n",
      "\n",
      ". ",
      "? ",
      "! ",
      "; ",
      ", ",
      " ",
      ""
            ]
    
  )
  documents = filter_references(documents)
  for doc in documents:
    doc.page_content = clean_text(doc.page_content)

  chunks = text_splitter.split_documents(documents)
  # Remove extremely short chunks
  chunks = [
    chunk for chunk in chunks
    if len(chunk.page_content.strip()) >= 30
    ]
  return chunks


if __name__ == "__main__":
  documents = Load_pdf("data/papers")
  chunks = split_documents(documents)
  print(f"Total chunks created: {len(chunks)}")
  chunk_length = [len(chunk.page_content) for chunk in chunks]
  print(f"Average chunk length: {sum(chunk_length) / len(chunk_length)}")
  print(f"Minimum chunk length: {min(chunk_length)}")
  print(f"Maximum chunk length: {max(chunk_length)}")
  # Print a random sample of 3 chunks
  for i in random.sample(range(len(chunks)), min(10, len(chunks))):
    print(f"\nChunk {i + 1}:")
    print("Source:", chunks[i].metadata["source"])
    print("Page:", chunks[i].metadata["page"] + 1)
    print("Length:", len(chunks[i].page_content))
    print(chunks[i].page_content[:300])