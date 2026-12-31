# Session 16 pre-work: measure the deployed service

Branch: `session-16/pre-work` (stacked on `session-15/live`). PR base: `session-15/live`.
Reference: course repo, `origin/session_15_live..origin/session_16`.

## Decisions

- New package `evals/deployed/`: the existing evals run in-process, this one goes over HTTP.
- Hours, not engineer-days: it is the unit of our corpus and of `RagEstimate`. The hours/days confusion found by the course
  cannot happen here.
- The expected figure is the sum of named corpus components, checked by a test, instead of an average per sector.
- The evaluation is not copied into the image: our gateway can be reached from outside with a password.
- `RequestContextMiddleware` is now pure ASGI and outermost, to measure streams until the end and to count rejected tokens.
- The agent (Responses API), the embeddings and the discarded answers are counted; they were blind spots here or in the course.
- Not ported: the Rails entrypoint, the image `chown` fix (our Dockerfile has no `chown`) and the deploy job changes (our
  server is a git clone, so it fetches its own files).

## Tasks

- [x] T1 `request_completed` event with tokens, cost and outcome per request.
- [x] T2 Golden set, HTTP harness and report.
- [x] T3 Dashboard (text, HTML, JSON).
- [x] T4 Run against a local API in production mode with a fake LLM.
- [ ] First real run: billed, left to the user. Then commit its report and fill in the results of `docs/evaluation.md`.
