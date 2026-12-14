from langchain_community.callbacks import get_openai_callback


def track_module(name, func, *args, **kwargs):

    with get_openai_callback() as cb:
        result = func(*args, **kwargs)

    usage = {
        "module": name,
        "prompt_tokens": cb.prompt_tokens,
        "completion_tokens": cb.completion_tokens,
        "total_tokens": cb.total_tokens,
        "requests": cb.successful_requests
    }

    return result, usage


def print_token_summary(usages):

    print("\n" + "=" * 55)
    print("TOKEN USAGE SUMMARY")
    print("=" * 55)

    total_prompt = 0
    total_completion = 0
    total_requests = 0

    for usage in usages:

        print(f"\nModule: {usage['module']}")
        print(f"Prompt Tokens: {usage['prompt_tokens']}")
        print(f"Completion Tokens: {usage['completion_tokens']}")
        print(f"Total Tokens: {usage['total_tokens']}")
        print(f"Requests: {usage['requests']}")

        total_prompt += usage["prompt_tokens"]
        total_completion += usage["completion_tokens"]
        total_requests += usage["requests"]

    print("\n" + "-" * 55)
    print(f"Total Prompt Tokens: {total_prompt}")
    print(f"Total Completion Tokens: {total_completion}")
    print(f"Total Tokens: {total_prompt + total_completion}")
    print(f"Total Requests: {total_requests}")
    print("=" * 55)

    