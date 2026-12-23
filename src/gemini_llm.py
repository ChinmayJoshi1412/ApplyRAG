"""Gemini-backed retrieval-augmented answer generation."""

import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")


def generate_answer(question: str, context: list[dict]) -> str:
    """Generate an answer grounded in retrieved document chunks using Gemini."""
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")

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
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": 0.5},
        )
    except Exception as exc:
        raise RuntimeError(f"Gemini request failed for model '{GEMINI_MODEL}': {exc}") from exc

    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError(f"Gemini returned an empty answer for model '{GEMINI_MODEL}'.")
    return answer
