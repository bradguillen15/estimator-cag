# RAG generation quality (RAGAS), session 11

Status: measured on 2026-12-01, one run (generator `anthropic/claude-sonnet-5-5`, no fallback; judge `gpt-4o-mini`).
Raw output: [RESULTS.md](RESULTS.md). Generation cost about $0.09 for the five estimates, plus the judge calls.

## Method

- **Generator under test**: `POST /api/v1/estimate/rag` logic (`RagEstimationService`): retrieval configuration C
  (vector + cross-encoder rerank, `RAG_RETRIEVAL_K` chunks), then the structured LLM call with the versioned prompt
  (`RAG_PROMPT_VERSION`, default `v2`, line-level citations).
- **Queries**: the five budget queries q1-q5 of `evals/retrieval/golden_set.json` (the same ones the retrieval eval uses).
- **Ground truth**: the `ground_truth` field of each query, phrased as a reference answer (as in the course golden set):
  "Reference estimate: about N h, grounded mainly in <first relevant budget>", then every relevant budget with its
  recorded total and per-component hours from `data/budgets_sample.json`. A first version phrased it as a note about the
  dataset ("Reference derived only from..."); the judge then rated every chunk as not useful for that "answer" and
  context precision came out 0.0 even with the right budgets retrieved, so it was rewritten with the same figures. No figure is invented; `tests/test_retrieval_eval_helpers.py` cross-checks them.
  It is a reference of what the history says, not an expert estimate of the new project, so context recall and precision
  measure "does the context carry the historical figures", not "is the estimate exactly right".
- **Per query**: `question` = the query, `answer` = the generated estimate rendered as text (`samples.render_answer`:
  summary, total, one line per component with hours or "no historical data", assumptions), `contexts` = the exact chunk
  texts handed to the model (recorded from the retriever), `ground_truth` as above.
- **Metrics** (RAGAS 0.4, `ragas.metrics.collections`): `faithfulness` (answer claims supported by the contexts),
  `answer_relevancy` (answer addresses the question; uses embeddings), `context_precision` (relevant chunks ranked first,
  judged against the ground truth), `context_recall` (ground truth covered by the contexts).
- **Judge**: OpenAI chat model `gpt-4o-mini` (`--judge-model` to change) and `text-embedding-3-small`.
- **Failure handling**: a metric that errors for a query is reported as `n/a` and excluded from the average. The judge
  runs with `max_tokens=4096`: with the default budget, faithfulness statement extraction on a line-itemised estimate
  was cut off (`IncompleteOutputException`).

## Run

```bash
uv run python -m evals.generation.ragas_run            # all five queries
uv run python -m evals.generation.ragas_run --limit 1  # cheaper smoke run
```

Needs `OPENAI_API_KEY`, the `LLM_MODELS` keys and Postgres with the budgets ingested. It overwrites
`evals/generation/RESULTS.md` with the table below filled from the real run.

### Stages, regression gate and monitor (session 11 live)

`stages.py` holds named stage configs as data and the pure gate logic; `ragas_run.py` builds the generator with the matching
flags (`--config baseline|gate|augment|full`: hallucination gate and/or context augmentation; the default `baseline` is the
run above). Billed, never part of pytest/CI:

```bash
uv run python -m evals.generation.ragas_run --gate --config full   # exit 1 (BLOCK) on a regression or a dangling citation
uv run python -m evals.generation.ragas_run --monitor              # faithfulness + answer_relevancy only (no ground truth)
uv run python -m evals.generation.ragas_run --compare              # every config, one scoreboard
```

`--gate` compares the four averages with `evals/generation/baseline.json` (the numbers of the table below) and fails a
metric that drops more than 0.05 under its baseline, a metric that could not be scored, or any dangling citation. The four
are read together on purpose (Goodhart's law: one metric optimised alone stops measuring quality). `--gate`, `--monitor`
and `--compare` do not overwrite `RESULTS.md`. Synthesis is not a stage here: it only affects task hours.

## Results

| query | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| q1 | 0.577 | 0.519 | 1.000 | 0.500 |
| q2 | 0.667 | 0.563 | 1.000 | 1.000 |
| q3 | 0.200 | 0.077 | 1.000 | 1.000 |
| q4 | 0.792 | 0.570 | 1.000 | 1.000 |
| q5 | 0.448 | 0.425 | 1.000 | 1.000 |
| **average** | 0.537 | 0.431 | 1.000 | 0.900 |

Citation check on the same run: 0 dangling citations; 16 grounded and 9 insufficient lines out of 25.

## Note

Retrieval is not the bottleneck: context precision is 1.0 on every query and recall 0.90 (only q1 misses, consistent with the
marketplace budget BUD-2024-006 not being retrieved), so the weak side is generation, with faithfulness at 0.54 and answer
relevancy at 0.43. The low faithfulness is largely by design: the judged answer includes the ungrounded lines ("no
historical data"), their rationale and the assumptions, which by construction are not in the context, and q3 (0.20) is
the query with the most of them (3 of 6 lines). The next change to try is to score faithfulness on the grounded lines
only, and to make the summary restate the scope of the request, since answer relevancy penalises an answer that is mostly
hour figures.
