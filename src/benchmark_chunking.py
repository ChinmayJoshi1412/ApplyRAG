import argparse
import json
import os
import re
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from sentence_transformers import SentenceTransformer

from doc_ingestion import load_documents


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
DEFAULT_MODELS = [
    "all-MiniLM-L6-v2",
    "multi-qa-MiniLM-L6-cos-v1",
    "BAAI/bge-small-en-v1.5",
]
DEFAULT_TECHNIQUES = ["recursive", "character", "sentence", "paragraph"]


def chunk_recursive(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_text(text)


def chunk_character(text):
    splitter = CharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separator="",
    )
    return splitter.split_text(text)


def chunk_sentence(text):
    import re

    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    chunks = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= CHUNK_SIZE:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            if len(sentence) <= CHUNK_SIZE:
                current = sentence
            else:
                chunks.extend(chunk_character(sentence))
                current = ""

    if current:
        chunks.append(current)

    return chunks


def chunk_paragraph(text):
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    chunks = []
    current = ""

    for block in blocks:
        if len(current) + len(block) + 2 <= CHUNK_SIZE:
            current = f"{current}\n\n{block}".strip()
        else:
            if current:
                chunks.append(current)
            if len(block) <= CHUNK_SIZE:
                current = block
            else:
                chunks.extend(chunk_recursive(block))
                current = ""

    if current:
        chunks.append(current)

    return chunks


CHUNKERS = {
    "recursive": chunk_recursive,
    "character": chunk_character,
    "sentence": chunk_sentence,
    "paragraph": chunk_paragraph,
}


def get_chunks(documents, technique):
    chunker = CHUNKERS[technique]
    chunk_records = []

    for source, text in documents.items():
        for chunk_index, chunk in enumerate(chunker(text)):
            if chunk.strip():
                chunk_records.append((chunk.strip(), source, chunk_index))

    return chunk_records


def benchmark(documents, eval_items, models, techniques, k):
    results = []

    for model_name in models:
        print(f"\nLoading embedding model: {model_name}")
        model = SentenceTransformer(model_name)

        for technique in techniques:
            records = get_chunks(documents, technique)
            texts = [record[0] for record in records]

            if not texts:
                continue

            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            client = chromadb.EphemeralClient()
            model_slug = re.sub(r"[^a-zA-Z0-9]+", "_", model_name).strip("_").lower()
            collection_name = f"benchmark_{model_slug}_{technique}"
            collection = client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            collection.add(
                ids=[f"{technique}-{index}" for index in range(len(records))],
                documents=texts,
                embeddings=embeddings.tolist(),
                metadatas=[
                    {"source": record[1], "chunk_index": record[2]}
                    for record in records
                ],
            )

            hits = 0
            misses = []
            answerable = [item for item in eval_items if item["expected_source"]]

            for item in answerable:
                query_embedding = model.encode(
                    [item["question"]],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ).tolist()
                response = collection.query(query_embeddings=query_embedding, n_results=k)
                returned_sources = [
                    metadata["source"] for metadata in response["metadatas"][0]
                ]

                if item["expected_source"] in returned_sources:
                    hits += 1
                else:
                    misses.append(
                        {
                            "question": item["question"],
                            "expected": item["expected_source"],
                            "returned": returned_sources,
                        }
                    )

            recall = hits / len(answerable) if answerable else 0.0
            results.append(
                {
                    "model": model_name,
                    "technique": technique,
                    "chunk_size": CHUNK_SIZE,
                    "chunk_overlap": CHUNK_OVERLAP,
                    "chunks": len(records),
                    "recall": recall,
                    "hits": hits,
                    "answerable": len(answerable),
                    "misses": misses,
                }
            )

            print(
                f"  {technique:10s} | Recall@{k}: {recall:.2%} "
                f"({hits}/{len(answerable)}) | {len(records)} chunks"
            )

    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs-dir", default=os.getenv("DOCUMENTS_DIR"))
    parser.add_argument("--eval-set", default="eval_set.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--techniques", nargs="+", choices=CHUNKERS, default=DEFAULT_TECHNIQUES)
    parser.add_argument("--output", default="chunking_benchmark.json")
    return parser.parse_args()


def main():
    load_dotenv()
    args = parse_args()

    if not args.docs_dir:
        raise ValueError("Set DOCUMENTS_DIR or pass --docs-dir")

    docs_dir = Path(args.docs_dir)
    files = [path for path in docs_dir.iterdir() if path.is_file()]
    documents = load_documents(files)

    with open(args.eval_set, "r", encoding="utf-8") as eval_file:
        eval_items = json.load(eval_file)

    results = benchmark(documents, eval_items, args.models, args.techniques, args.k)

    results.sort(key=lambda result: result["recall"], reverse=True)
    print("\nRanking:")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['model']} + {result['technique']} "
            f"- Recall@{args.k}: {result['recall']:.2%}"
        )

    with open(args.output, "w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2)

    print(f"\nDetailed results: {args.output}")


if __name__ == "__main__":
    main()
