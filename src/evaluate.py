# evaluate.py
import json
from retrieve import retrieve
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

def evaluate(eval_path="eval_set.json", k=5):
    with open(eval_path) as f:
        items = json.load(f)

    answerable = [it for it in items if it["expected_source"] is not None]
    unanswerable = [it for it in items if it["expected_source"] is None]

    hits = 0
    misses = []
    for it in answerable:
        results = retrieve(it["question"], k=k)
        sources = {r["source"] for r in results}
        if it["expected_source"] in sources:
            hits += 1
        else:
            misses.append((it["question"], it["expected_source"], sorted(sources)))

    recall = hits / len(answerable) if answerable else 0.0
    print(f"Recall@{k}: {recall:.2%} ({hits}/{len(answerable)} answerable questions)")

    if misses:
        print("\nMisses:")
        for q, expected, got in misses:
            print(f"  Q: {q}\n    expected {expected}, got {got}")

    print(f"\nUnanswerable questions in set: {len(unanswerable)} (inspect these manually)")

if __name__ == "__main__":
    evaluate()