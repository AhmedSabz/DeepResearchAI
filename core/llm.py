
import ollama

MODEL = "qwen2.5:3b"


def generate_response(
    prompt: str,
    stream: bool = True,
    json_mode: bool = False,
    max_tokens: int = 512
) -> str:

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an expert AI research assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        stream=stream,
        format="json" if json_mode else "",
        options={
            "temperature": 0.2,
            "num_predict": max_tokens
        }
    )

    if not stream:
        return response["message"]["content"]

    full_response = ""

    for chunk in response:

        content = chunk["message"]["content"]

        print(content, end="", flush=True)

        full_response += content

    return full_response
