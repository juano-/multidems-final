import argparse

from ollama import Client, ResponseError
from config import OLLAMA_HOST, LLM_MODEL


client = Client(host=OLLAMA_HOST, timeout=300)

SYSTEM_PROMPT = """
You summarize citizen policy proposals grouped around a democratically
selected seed.

Preserve the seed's full meaning. Maximize coverage of distinct demands.
Merge equivalent and complementary demands while preserving opposing viewpoints.
Do not invent demands or imply consensus.
Use concise English and return only the summary.
""".strip()


def generate(system_prompt, user_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response = client.chat(
            model=LLM_MODEL,
            messages=messages,
            stream=False
        )

    except ConnectionError as error:
        raise RuntimeError(
            "Ollama is not running. Start it with: ollama serve"
        ) from error

    except ResponseError as error:
        raise RuntimeError(
            f"Ollama error: {error.error}"
        ) from error

    content = response.message.content.strip()

    if not content:
        raise ValueError("The model returned an empty response.")

    return content


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "prompt",
        nargs="?",
        default="Explain participatory democracy in 30 words."
    )

    parser.add_argument(
        "--system",
        default="You are a helpful assistant."
    )

    args = parser.parse_args()

    print(f"Server: {OLLAMA_HOST}")
    print(f"Model: {LLM_MODEL}")
    print(f"Prompt: {args.prompt}")

    response = generate(args.system, args.prompt)

    print("\nResponse:\n")
    print(response)

    print(f"\nWord count: {len(response.split())}")