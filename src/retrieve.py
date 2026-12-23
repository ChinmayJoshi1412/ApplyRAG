import chromadb
import argparse
import sys
from sentence_transformers import SentenceTransformer
from init_chroma import collection
from init_embedder import init_embedding_model
from llm import generate_answer
from dotenv import load_dotenv

embedder = None

load_dotenv()

def get_embedder():
    global embedder
    if embedder is None:
        embedder = init_embedding_model()
    return embedder

def retrieve(question: str, k: int = 5):
    q_emb = get_embedder().encode([question], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k)
    return [
        {"text": doc, "source": meta["source"], "distance": dist}
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def answer_question(question: str, k: int = 5) -> str:
    """Retrieve relevant chunks and answer the question with the Ollama LLM."""
    context = retrieve(question, k=k)
    if not context:
        raise RuntimeError(
            "No document chunks were retrieved. Run the ingestion script first."
        )
    return generate_answer(question, context)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a question against the indexed documents."
    )
    parser.add_argument(
        "question",
        nargs="+",
        help="Question text; quote it or provide it as multiple words.",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=5,
        help="Number of document chunks to retrieve (default: 5).",
    )
    args = parser.parse_args()

    question = " ".join(args.question)
    print("Loading the embedding model and searching documents...", file=sys.stderr)
    try:
        answer = answer_question(question, k=args.k)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print("\nAnswer:\n", flush=True)
    print(answer, flush=True)


if __name__ == "__main__":
    main()
