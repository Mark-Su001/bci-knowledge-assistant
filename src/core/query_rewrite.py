
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .utils import format_history


def rewrite_query(question, llm, history=None):

    prompt = ChatPromptTemplate.from_template(
        """
You are an expert in Brain-Computer Interfaces (BCI)
and academic scientific literature retrieval.

Rewrite the user's question into a search-friendly query.

Important rules:

1. Preserve the exact information need of the original question.
2. Identify the main technical concept and the specific
   aspect the user wants to investigate.
3. Use terminology commonly found in scientific papers.
4. Add synonyms or closely related technical expressions
   only when they directly help retrieve relevant documents.
5. Do not introduce new research topics or mechanisms
   that the user did not ask about.
6. Do not make the query unnecessarily broad or long.
7. Do not answer the question.
8. Return only the rewritten query.

Conversation History:
{history}

Use the history only to resolve pronouns or elliptical
references (e.g. "it", "its advantages") into the concrete
entities from earlier turns. Do not carry over the previous
answer into the new query.

Examples:

Original:
Why is P300 slow?

Rewritten:
What factors limit the response speed and information
transfer rate of P300-based BCI systems?

Original:
How does MI work?

Rewritten:
What are the principles and neural mechanisms of
motor imagery-based brain-computer interfaces?

Original:
Why do BCI systems fail?

Rewritten:
What are the main technical and practical limitations
of EEG-based brain-computer interface systems?

Original question:
{question}

Rewritten query:
        """
    )

    chain = prompt | llm | StrOutputParser()

    rewritten_question = chain.invoke({
        "question": question,
        "history": format_history(history)
    })

    return rewritten_question.strip()


if __name__ == "__main__":

    from .rag_pipeline import get_rag_chain

    vector_store, chain, llm = get_rag_chain()

    test_questions = [
        "Why is P300 slow?",
        "How does MI work?",
        "Why do BCI systems fail?"
    ]

    for question in test_questions:

        rewritten = rewrite_query(question, llm)

        print("\nOriginal Question:")
        print(question)

        print("\nRewritten Query:")
        print(rewritten)

        print("-" * 60)
