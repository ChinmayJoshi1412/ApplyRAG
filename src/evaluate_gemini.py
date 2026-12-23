"""Run evaluation questions through retrieval and Gemini, saving each answer."""

import argparse
import json
from pathlib import Path

from gemini_llm import generate_answer
from retrieve import retrieve

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def answer_question_gemini(question: str, k: int = 5) -> tuple[str, list[dict]]:
    context = retrieve(question, k=k)
    if not context:
        raise RuntimeError("No document chunks were retrieved. Run ingestion first.")
    return generate_answer(question, context), context


def evaluate(input_path: Path, output_path: Path, k: int = 5) -> None:
    with input_path.open(encoding="utf-8") as file:
        questions = json.load(file)

    results = []
    for index, item in enumerate(questions, start=1):
        question = item["question"]
        print(f"[{index}/{len(questions)}] {question}", flush=True)
        result = dict(item)
        try:
            answer, context = answer_question_gemini(question, k=k)
            result["llm_answer"] = answer
            result["retrieved_chunks"] = context
            result["error"] = None
            print(answer, flush=True)
        except Exception as exc:
            result["llm_answer"] = None
            result["retrieved_chunks"] = []
            result["error"] = str(exc)
            print(f"ERROR: {exc}", flush=True)
        results.append(result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Saved {len(results)} result(s) to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Gemini answers against the indexed documents."
    )
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "eval_set_llm.json")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "eval_set_gemini_results.json"
    )
    parser.add_argument("-k", type=int, default=5, help="Retrieved chunks per question.")
    args = parser.parse_args()
    evaluate(args.input, args.output, k=args.k)


if __name__ == "__main__":
    main()
