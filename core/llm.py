
import ollama

MODEL = "qwen2.5:3b"


def generate_response(prompt: str) -> str:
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
        options={"temperature": 0.2}
    )

    return response["message"]["content"]
