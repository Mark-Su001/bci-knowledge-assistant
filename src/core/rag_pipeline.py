import os
import logging

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .retriever import load_vector_store
from .token_tracker import track_module, print_token_summary
from .context_filter import filter_context
from .query_rewrite import rewrite_query
from .citation_verifier import verify_citations
# ==============================
# Clean Answer for Display
# ==============================

def clean_answer_for_display(answer):

    import re

    display_answer = re.sub(
        r"\s*\[Source\s+\d+\]",
        "",
        answer
    )

    return display_answer

# ==============================
# Logging Configuration
# ==============================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
    force=True
)

logger = logging.getLogger(__name__)

# Suppress third-party HTTP logs
for name in [
    "httpx",
    "httpcore",
    "openai",
    "langchain",
    "langchain_core"
]:
    logging.getLogger(name).setLevel(logging.WARNING)


# ==============================
# API Configuration
# ==============================

load_dotenv()

api = os.getenv("DEEPSEEK_API_KEY")


# ==============================
# Initialize RAG Components
# ==============================

def get_rag_chain():

    vector_store = load_vector_store()

    llm = ChatOpenAI(
        model_name="deepseek-v4-pro",
        api_key=api,
        base_url="https://api.deepseek.com"
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are a scientific research assistant specializing in
Brain-Computer Interfaces (BCI) and EEG.

Answer the user's question using ONLY the provided context.

Rules:
1. Use only information supported by the context.
2. Do not introduce external knowledge or unsupported claims.
3. If the context does not contain enough information,
   explicitly state that.
4. Explain technical concepts clearly and accurately.
5. Organize comparisons using clear dimensions.
6. Avoid unnecessary repetition.
7. Keep the answer concise but informative.

Citation rules:
1. Every factual claim must be supported by the provided context.
2. Add citations immediately after relevant claims,
   using [Source 1], [Source 2], etc.
3. Only use source numbers that exist in the context.
4. Never invent source numbers, page numbers, or quotations.
5. If multiple sources support a claim, cite them together.
6. Do not generalize findings from a specific study
   to all BCI systems.
7. If the context does not support a claim, do not include it.

Language Rules:
1. Answer in the same language as the user's original question.
2. Keep technical terms in English when appropriate.

Context:
{context}

Question:
{question}

Answer:
"""
    )

    chain = prompt | llm | StrOutputParser()

    return vector_store, chain, llm


# ==============================
# Context Sufficiency Detection
# ==============================

def check_context_sufficiency(question, docs, llm):

    prompt = ChatPromptTemplate.from_template(
        """
You are evaluating the sufficiency of retrieved scientific
documents for a Brain-Computer Interface (BCI) research question.

Your task is to determine whether the provided documents
contain enough relevant information to answer the question.

Rules:
1. Evaluate the actual information in the documents,
   not just whether they mention the same topic.
2. The documents must contain meaningful evidence
   that addresses the user's information need.
3. Do not assume information that is not explicitly provided.
4. If the documents only discuss a related topic
   without answering the question, mark them INSUFFICIENT.
5. If the documents provide useful evidence for answering
   the question, mark them SUFFICIENT.
6. Be conservative when making this decision.

Question:
{question}

Retrieved Context:
{context}

Return exactly one word:
SUFFICIENT or INSUFFICIENT.
"""
    )

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "question": question,
        "context": context
    })

    decision = result.strip().upper().strip(" .")

    logger.info("Context sufficiency: %s", decision)

    return decision == "SUFFICIENT"

# ==============================
# Main RAG Pipeline
# ==============================

def ask_question(question):

    original_question = question

    usages = []

    vector_store, chain, llm = get_rag_chain()

    logger.info("Original question: %s", original_question)

    # 1. Query Rewriting
    logger.info("Starting query rewriting...")

    rewritten_question, usage = track_module(
    "Query Rewriting",
    rewrite_query,
    original_question,
    llm)

    usages.append(usage)

    logger.info("Rewritten query: %s", rewritten_question)

    # 2. Retrieval
    docs = vector_store.max_marginal_relevance_search(
        rewritten_question,
        k=5,
        fetch_k=10
    )

    logger.info("Retrieved %d documents", len(docs))

    # 3. Context Filtering
    filtered_docs, usage = track_module(
    "Context Filtering",
    filter_context,
    original_question,
    docs,
    llm)
    
    usages.append(usage)

    logger.info(
        "Context filtering: %d -> %d documents",
        len(docs),
        len(filtered_docs)
    )

    # 4. Check whether relevant documents exist
    if not filtered_docs:

        logger.warning("No relevant documents found.")

        answer = (
            "The retrieved documents do not contain "
            "sufficient relevant information to answer "
            "this question."
        )

        display_answer = answer

        verification = (
            "Citation verification skipped: "
            "no relevant documents."
        )
        print_token_summary(usages)

        return answer, display_answer, filtered_docs, verification

    # 5. Context Sufficiency Detection
    logger.info("Starting context sufficiency detection...")

    is_sufficient, usage = track_module(
    "Context Sufficiency",
    check_context_sufficiency,
    original_question,
    filtered_docs,
    llm)
    
    usages.append(usage)

    if not is_sufficient:

        logger.warning(
            "Retrieved context is insufficient. "
            "Answer generation skipped."
        )

        answer = (
            "The retrieved documents do not contain "
            "sufficient information to answer this question."
        )

        display_answer = answer

        verification = (
            "Citation verification skipped: "
            "insufficient context."
        )
        print_token_summary(usages)
        return answer, display_answer, filtered_docs, verification

    # 6. Build Context
    context = ""

    for i, doc in enumerate(filtered_docs, 1):

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        if isinstance(page, int):
            page += 1

        context += f"""
[Source {i}]
File: {source}
Page: {page}

Content:
{doc.page_content}
"""

    # 7. Answer Generation
    logger.info("Starting answer generation...")

    answer, usage = track_module(
    "Answer Generation",
    chain.invoke,
    {
        "context": context,
        "question": original_question
    })
    
    usages.append(usage)

    logger.info("Answer generation completed")

    # 8. Citation Verification
    logger.info("Starting citation verification...")

    verification, usage = track_module(
    "Citation Verification",
    verify_citations,
    answer,
    filtered_docs,
    llm)
    
    usages.append(usage)

    logger.info("Citation verification completed")

    # 9. Clean Answer for Display
    display_answer = clean_answer_for_display(answer)

    logger.info("Display answer generated")

    print_token_summary(usages)

    return answer, display_answer, filtered_docs, verification


# ==============================
# Command Line Testing
# ==============================

if __name__ == "__main__":

    question = input("Ask a BCI question: ")

    answer, display_answer, docs, verification = ask_question(question)

    print("\nAnswer:")
    print(display_answer)

    print("\nCitation Verification:")
    print(verification)

    print("\nRetrieved Documents:")

    import re

    cited_sources = set(
        int(num)
        for num in re.findall(
            r"\[Source\s+(\d+)\]",
            answer
        )
    )

    print("\nSources:")

    for i, doc in enumerate(docs, 1):

        if i not in cited_sources:
            continue

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        if isinstance(page, int):
            page += 1

        print(f"\n[Source {i}]")
        print(f"File: {source}")
        print(f"Page: {page}")
        print("Original passage:")
        print(doc.page_content)