# RAG generation quality (RAGAS), session 11

Status: **Results pending: not run yet.** The run is billed and needs a live Postgres with the corpus, so it is executed by
the user. Nothing in this file is a measured number.

## Method

- **Generator under test**: `POST /api/v1/estimate/rag` logic (`RagEstimationService`): retrieval configuration C
  (vector + cross-encoder rerank, `RAG_RETRIEVAL_K` chunks), then the structured LLM call with the versioned prompt
  (`RAG_PROMPT_VERSION`, default `v2`, line-level citations).
- **Queries**: the five budget queries q1-q5 of `evals/retrieval/golden_set.json` (the same ones the retrieval eval uses).
- **Ground truth**: the `ground_truth` field of each query. It is derived only from the recorded `estimated_hours` of the
  query's relevant budgets in `data/budgets_sample.json` (each relevant budget with its recorded total and per-component
  hours, plus the range of those totals). No figure is invented; `tests/test_retrieval_eval_helpers.py` cross-checks them.
  It is a reference of what the history says, not an expert estimate of the new project, so context recall and precision
  measure "does the context carry the historical figures", not "is the estimate exactly right".
- **Per query**: `question` = the query, `answer` = the generated estimate rendered as text (`samples.render_answer`:
  summary, total, one line per component with hours or "no historical data", assumptions), `contexts` = the exact chunk
  texts handed to the model (recorded from the retriever), `ground_truth` as above.
- **Metrics** (RAGAS 0.4, `ragas.metrics.collections`): `faithfulness` (answer claims supported by the contexts),
  `answer_relevancy` (answer addresses the question; uses embeddings), `context_precision` (relevant chunks ranked first,
  judged against the ground truth), `context_recall` (ground truth covered by the contexts).
- **Judge**: OpenAI chat model `gpt-4o-mini` (`--judge-model` to change) and `text-embedding-3-small`.
- **Failure handling**: a metric that errors for a query is reported as `n/a` and excluded from the average.

## Run

```bash
uv run python -m evals.generation.ragas_run            # all five queries
uv run python -m evals.generation.ragas_run --limit 1  # cheaper smoke run
```

Needs `OPENAI_API_KEY`, the `LLM_MODELS` keys and Postgres with the budgets ingested. It overwrites
`evals/generation/RESULTS.md` with the table below filled from the real run.

## Results

Results pending: not run yet.

| query | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| q1 | pending | pending | pending | pending |
| q2 | pending | pending | pending | pending |
| q3 | pending | pending | pending | pending |
| q4 | pending | pending | pending | pending |
| q5 | pending | pending | pending | pending |
| **average** | pending | pending | pending | pending |

## Note (2-3 sentences, to be written after the run)

_Placeholder: describe which metric is weakest, the likely cause, and the next change to try, using the measured numbers
only._
