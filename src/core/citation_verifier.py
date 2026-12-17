import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .utils import format_source


def verify_citations(answer, docs, llm):

    if not docs:
        return "Citation verification skipped: no source documents."

    # Extract citation numbers from the answer
    cited_ids = {
        int(x)
        for x in re.findall(r"\[Source\s+(\d+)\]", answer)
    }

    if not cited_ids:
        return "Citation verification skipped: no citations found."

    # Identify invalid citation numbers
    valid_ids = set(range(1, len(docs) + 1))
    invalid_ids = cited_ids - valid_ids

    # Build source context
    source_context = ""

    for i, doc in enumerate(docs, 1):

        filename, page = format_source(doc)

        source_context += f"""
[Source {i}]
File: {filename}
Page: {page}

Content:
{doc.page_content}
"""

    verification_prompt = ChatPromptTemplate.from_template(
        """
You are a citation verification assistant.

Check whether each cited claim in the answer
is supported by its cited source passages.

Rules:
1. Identify each factual claim and its citations.
2. Check whether the exact cited sources support the claim.
3. Do not accept a source just because it discusses
   the same general topic.
4. If a claim is only partially supported, mark it
   Partially Supported.
5. If a citation does not support the claim, mark it
   Not Supported.
6. Do not invent evidence.

Additional Verification Rules:

1. Evaluate each claim independently.

2. A claim should be marked as Supported only
   when all its key statements are explicitly
   supported by the cited source.

3. If only part of a claim is supported,
   mark it as Partially Supported.

4. Do not generalize findings from a single
   paper to the entire research field.

5. Preserve the original scope, conditions,
   and limitations of the cited source.

6. Distinguish between the authors' opinions,
   reported experimental findings, and
   established scientific conclusions.

7. Consider the publication date when evaluating
   claims about research trends or literature reviews.

Invalid citation numbers detected:
{invalid_ids}

Use these statuses:
- Supported
- Partially Supported
- Not Supported
- Invalid Citation

Return a structured report with:
Claim, Citation, Status, Explanation.

Retrieved Documents:
{context}

Answer:
{answer}

Verification Report:
"""
    )

    verification_chain = (
        verification_prompt
        | llm
        | StrOutputParser()
    )

    result = verification_chain.invoke({
        "context": source_context,
        "answer": answer,
        "invalid_ids": (
            ", ".join(map(str, sorted(invalid_ids)))
            if invalid_ids else "None"
        )
    })

    return result