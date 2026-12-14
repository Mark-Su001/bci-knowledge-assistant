import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.callbacks import get_openai_callback

load_dotenv()

llm = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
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