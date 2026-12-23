"""Run the LLM against every question in an evaluation set and save its answers."""

import argparse
import json
from pathlib import Path

from retrieve import answer_question


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def evaluate_llm(input_path: Path, output_path: Path, k: int = 5) -> None:
    with input_path.open(encoding="utf-8") as file:
        questions = json.load(file)

    results = []
    total = len(questions)
    for index, item in enumerate(questions, start=1):
        question = item["question"]
        print(f"[{index}/{total}] {question}", flush=True)
        result = dict(item)
        try:
            result["llm_answer"] = answer_question(question, k=k)
            result["error"] = None
        except Exception as exc:
            result["llm_answer"] = None
            result["error"] = str(exc)
        results.append(result)
        print(result["llm_answer"] or f"ERROR: {result['error']}\n", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Saved {total} result(s) to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run evaluation questions through the retrieval-augmented LLM."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "eval_set_llm.json",
        help="JSON file containing question objects (default: eval_set_llm.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval_set_llm_results.json",
        help="Where to save model answers (default: eval_set_llm_results.json).",
    )
    parser.add_argument(
        "-k", type=int, default=5, help="Retrieved chunks per question (default: 5)."
    )
    args = parser.parse_args()
    evaluate_llm(args.input, args.output, k=args.k)


if __name__ == "__main__":
    main()
