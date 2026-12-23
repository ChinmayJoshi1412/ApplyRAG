"""Ollama LLM configuration and retrieval-augmented answer generation."""

import os

from dotenv import load_dotenv
from ollama import Client, ResponseError

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST")
# Ollama's local tag for Qwen3.5 2B. Override this if the model was imported
# under a different tag (for example, OLLAMA_MODEL=Qwen/Qwen3.5-2B).
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")


def get_llm_client() -> Client:
    """Create an Ollama client using the configured local Ollama server."""
    return Client(host=OLLAMA_HOST)


def generate_answer(question: str, context: list[dict]) -> str:
    """Answer a question using retrieved document chunks as grounding context."""
    context_text = "\n\n".join(
        f"[Source: {item['source']}]\n{item['text']}" for item in context
    )
    prompt = f"""Answer the question using only the provided context.
    If the context does not contain the answer, say that it is not available in the
    provided documents. Do not invent facts. Cite the source filename when useful.

    Context:
    {context_text}

    Question: {question}
    Answer:"""

    try:
        response = get_llm_client().chat(
            model=OLLAMA_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise retrieval-augmented assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.5},
        )
    except ResponseError as exc:
        if exc.status_code == 404:
            raise RuntimeError(
                f"Ollama model '{OLLAMA_MODEL}' is unavailable. "
                f"Run `ollama pull {OLLAMA_MODEL}` or set OLLAMA_MODEL."
            ) from exc
        raise RuntimeError(f"Ollama request failed: {exc}") from exc

    # ``ollama.chat`` returns a ChatResponse object. Accessing the typed
    # message field avoids silently producing an empty value with older client
    # versions that do not implement mapping-style access consistently.
    content = response.message.content.strip()
    if not content:
        raise RuntimeError(
            f"Ollama returned an empty answer for model '{OLLAMA_MODEL}'. "
            "Verify that the model is installed and supports chat generation."
        )
    return content
