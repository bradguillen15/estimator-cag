# Evaluation and monitoring of the running service

The smoke test says the deployed service **answers**. These two tools say whether it answers **well**, and at what price.

| | Golden set (`evals.deployed.run`) | Dashboard (`evals.deployed.dashboard`) |
|---|---|---|
| Measures | Quality, when you ask for it | Latency, cost and errors of the real traffic |
| Reads | `POST /api/v1/estimate/rag`, over HTTP | The JSON logs of `ai-service` |
| Costs money | **Yes, billed**: 6 estimates per run | No |

Neither runs in CI, which never calls a model. The other `evals/` packages call the code in-process; this one tests what
is deployed: configuration, keys, corpus, prompts and network included.

## Golden set

[`evals/deployed/golden_set.json`](../evals/deployed/golden_set.json) has six requests and what **we** decided a good answer is.

- **The figure comes from the corpus.** Each case names the components of `data/budgets_sample.json` that match its scope;
  `expected_hours` is their sum. A test checks it, so changing the corpus without the golden set fails.
- **A range, not a number.** A case passes between 0.6 and 1.6 times that figure, rounded to tens.
- **One case must not be answered.** Certified avionics has no precedent in the corpus: the right answer is
  `insufficient_context`, without hours. The set is refused if that case is missing.

Two cases leave out a component of the budget that matches them best, one is written in Spanish, and one needs four budgets.

### Run it

The database needs the corpus (`data/budgets_sample.json`). Start with one case.

```bash
uv run python -m evals.deployed.run --base-url http://localhost:8000 --limit 1   # BILLED: 1 estimate
```

```bash
uv run python -m evals.deployed.run --base-url http://localhost:8000             # BILLED: 6 estimates
```

Credentials are read from the environment, never from arguments (a `--base-url` with a user or password is refused):

| Target | Variables |
|---|---|
| API with `pnpm dev` | None |
| Local gateway, `http://localhost:3000` | None (the gateway adds the service token) |
| Public site | `SMOKE_USER` and `SMOKE_PASSWORD`, like the smoke test |
| The API itself when it has a token | `AI_SERVICE_TOKEN` |

The course runs this inside the service image, because its AI service has no way in from outside. Ours has one, the
gateway with a password, so the evaluation stays out of the image.

### Read it

| Metric | Meaning |
|---|---|
| `within_range_rate` | Share of estimates inside their range. A failed request counts as a miss |
| `mean_absolute_error_hours` | How far they are, not only whether they fail |
| `abstention_correct` | It gave no number when there was no precedent. The safety metric |
| `citation_validity_rate` | Every grounded line cites chunks that were really retrieved |
| `mean_latency_ms`, `p95_latency_ms` | With six cases, p95 is the slowest one |

`n/a` means not measured, not fine. Each run saves `evals/deployed/reports/report-<UTC>.json`; commit the ones worth comparing,
because the series is what shows whether a prompt or model change made things worse. The command exits with 1 if any case fails.
The model is not deterministic: repeat a case before drawing a conclusion from it.

**Results: pending.** No billed run has been made yet.

## Dashboard

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml logs --no-log-prefix ai-service > ai.log
```

```bash
uv run python -m evals.deployed.dashboard --log-file ai.log --html dashboard.html
```

It needs `APP_ENV=production` (JSON logs) and `LOG_LEVEL=INFO`, which the production compose file sets. Compose keeps about
30 MB of logs per container, and a redeploy starts them again: save them first if you want the history.

Its only source is `request_completed`, one event per HTTP request emitted by `app/request_metrics.py`:

- **Complete.** It also counts rejected tokens, unknown routes, crashes, and streams that fail after answering 200.
- **Without noise.** Health probes are excluded. Routes are templates (`/api/v1/sessions/{session_id}`), so there is no session id
  in them. The event never carries the text of a request.
- **Cost** includes the agent, the embeddings, background indexing and the answers we discard (empty, cut or badly formed),
  because the provider bills them too. Prices come from LiteLLM's table; a model missing there logs `llm_price_unknown` and gets
  a generic price.
- **What it cannot see.** A call without reported usage, such as a stream the user closes, counts in `calls_without_cost`: the
  real cost is higher. A call that ends in a timeout does not count at all. The provider's invoice is the reference.

A request with cost 0 and no error was usually answered from the cache.
