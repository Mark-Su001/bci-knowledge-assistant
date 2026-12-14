from langchain_openai import ChatOpenAI
from langchain_community.callbacks import get_openai_callback

from src.core.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

llm = ChatOpenAI(
    model=LLM_MODEL,
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL
)

with get_openai_callback() as cb:

    response = llm.invoke("What is a brain-computer interface?")

    print("Response:")
    print(response.content)

    print("\nToken Usage:")
    print("Prompt Tokens:", cb.prompt_tokens)
    print("Completion Tokens:", cb.completion_tokens)
    print("Total Tokens:", cb.total_tokens)
    print("Total Cost:", cb.total_cost)
