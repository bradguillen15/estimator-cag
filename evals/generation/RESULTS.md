# RAGAS generation results

Written by `uv run python -m evals.generation.ragas_run` (overwritten on each run). See `REPORT.md` for the method.

- Judge chat model: `gpt-4o-mini`; embeddings: `text-embedding-3-small`
- RAG prompt version: `v2`; chunks in context (k): 8
- Queries: q1, q2, q3, q4, q5

| query | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| q1 | 0.577 | 0.519 | 1.000 | 0.500 |
| q2 | 0.667 | 0.563 | 1.000 | 1.000 |
| q3 | 0.200 | 0.077 | 1.000 | 1.000 |
| q4 | 0.792 | 0.570 | 1.000 | 1.000 |
| q5 | 0.448 | 0.425 | 1.000 | 1.000 |
| **average** | 0.537 | 0.431 | 1.000 | 0.900 |

`n/a` means RAGAS could not score that metric for that query (error or no usable output); it is excluded from the average.
