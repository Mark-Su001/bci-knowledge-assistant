from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

def Load_pdf(file_path: str):
    """
    Load a PDF file and return its content as a list of pages.

    Args:
        file_path (str): The path to the PDF file."""
    documents = []

    for file in Path(file_path).glob("*.pdf"):
        loader = PyPDFLoader(str(file))
        documents.extend(loader.load())

    return documents

import re
from langchain_core.documents import Document


def filter_references(documents):
    filtered_docs = []
    stopped_sources = set()

    # 按文件和页码排序
    documents = sorted(
        documents,
        key=lambda doc: (
            doc.metadata["source"],
            doc.metadata["page"]
        )
    )

    for doc in documents:
        source = doc.metadata["source"]

        # 该论文已经进入参考文献区域，跳过后续页面
        if source in stopped_sources:
            continue

        lines = doc.page_content.splitlines()
        keep_lines = []

        for line in lines:
            if re.match(
                r"^\s*(REFERENCES|BIBLIOGRAPHY|REFERENCES AND NOTES)\s*$",
                line,
                re.IGNORECASE
            ):
                stopped_sources.add(source)
                break

            keep_lines.append(line)

        content = "\n".join(keep_lines).strip()

        if content:
            filtered_docs.append(
                Document(
                    page_content=content,
                    metadata=doc.metadata.copy()
                )
            )

    return filtered_docs
