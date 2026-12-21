# Chunking and Embedding Benchmark Report

**Date:** 2026-12-21

## Objective

Compare four chunking techniques across three embedding models at a fixed chunk size of 500 characters. Retrieval quality was measured using Recall@5 against 15 answerable evaluation questions.

## Test Setup

- Chunk size: 500 characters
- Chunk overlap: 50 characters for recursive and character chunking
- Retrieval metric: Recall@5
- Evaluation questions: 15 answerable questions
- Index type: Temporary in-memory Chroma collections
- Collections: One separate collection per model and chunking combination
- Document count: 13
- Chunk count:
  - Recursive: 880
  - Character: 868
  - Sentence: 971
  - Paragraph: 875

## Models Tested

- `all-MiniLM-L6-v2`
- `multi-qa-MiniLM-L6-cos-v1`
- `BAAI/bge-small-en-v1.5`

## Results

| Rank | Model | Chunking Technique | Recall@5 | Hits |
|---:|---|---|---:|---:|
| 1 | `multi-qa-MiniLM-L6-cos-v1` | Sentence | 86.67% | 13/15 |
| 2 | `BAAI/bge-small-en-v1.5` | Recursive | 86.67% | 13/15 |
| 2 | `BAAI/bge-small-en-v1.5` | Character | 86.67% | 13/15 |
| 2 | `BAAI/bge-small-en-v1.5` | Paragraph | 86.67% | 13/15 |
| 5 | `all-MiniLM-L6-v2` | Recursive | 80.00% | 12/15 |
| 5 | `all-MiniLM-L6-v2` | Character | 80.00% | 12/15 |
| 5 | `all-MiniLM-L6-v2` | Paragraph | 80.00% | 12/15 |
| 5 | `multi-qa-MiniLM-L6-cos-v1` | Recursive | 80.00% | 12/15 |
| 5 | `multi-qa-MiniLM-L6-cos-v1` | Character | 80.00% | 12/15 |
| 5 | `BAAI/bge-small-en-v1.5` | Sentence | 80.00% | 12/15 |
| 11 | `multi-qa-MiniLM-L6-cos-v1` | Paragraph | 73.33% | 11/15 |
| 12 | `all-MiniLM-L6-v2` | Sentence | 66.67% | 10/15 |

## Analysis

### Embedding Models

- `BAAI/bge-small-en-v1.5` achieved the strongest consistent result: 86.67% Recall@5 with recursive, character, and paragraph chunking.
- `multi-qa-MiniLM-L6-cos-v1` achieved the highest result overall when paired with sentence chunking, at 86.67% Recall@5.
- `all-MiniLM-L6-v2` had a lower average result and achieved at most 80.00% Recall@5.
- `multi-qa-MiniLM-L6-cos-v1` was highly sensitive to chunking technique: it ranged from 73.33% to 86.67% Recall@5.

### Chunking Techniques

- Sentence chunking varied substantially between models, scoring 66.67% with MiniLM, 86.67% with the multi-QA model, and 80.00% with BGE-small.
- Recursive chunking was consistent across all models and is a strong general-purpose choice.
- Character and paragraph chunking were particularly strong with BGE-small.
- The benchmark does not show a chunking technique that is universally best across every model.

## Recommended Configuration

For the next retrieval test, evaluate these two configurations first:

1. `multi-qa-MiniLM-L6-cos-v1` with sentence chunking
2. `BAAI/bge-small-en-v1.5` with recursive chunking

Both achieved 86.67% Recall@5, the strongest observed score.

## Limitations

- Recall@5 only measures whether the expected document appears among the top five results.
- The evaluation set contains 15 answerable questions and may not represent every document-search scenario.
- PDF extraction quality and malformed PDF metadata may affect retrieval independently of embedding and chunking choices.
- Chunk size and overlap are only partially controlled in this test: sentence and paragraph chunking may naturally produce chunks below 500 characters.
- The result should be validated with additional queries and a larger evaluation set before selecting a production configuration.

## Conclusion

The test produced a tie for the strongest result. `multi-qa-MiniLM-L6-cos-v1` paired with sentence chunking and `BAAI/bge-small-en-v1.5` paired with recursive chunking both reached 86.67% Recall@5. BGE-small was also more robust across three chunking techniques, making it a strong default candidate for follow-up testing.
