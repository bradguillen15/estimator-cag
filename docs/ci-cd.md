# CI/CD

Workflow: [`.github/workflows/ci.yml`](../.github/workflows/ci.yml). It runs on every pull request, stacked ones included,
and on every push to `main`.

| Job | When | What |
|---|---|---|
| `api-tests`, `web-tests` | Always | `scripts/ci/api.sh` and `scripts/ci/web.sh`, the same as the pre-commit hook. Required by `main` |
| `coverage` | Always | Coveralls and the PR comment. Informational |
| `image-ai-service`, `image-gateway` | Always, after the tests | Builds both images. Publishes them to GHCR (tags: commit SHA and `latest`) only from `main` |
| `deploy` | Push to `main` with `CD_ENABLED=true` | [Deploys](deploy-ec2.md) that SHA over SSH, then runs the free smoke test |

- **CI never calls a model.** It would be slow, billed and different each time. Quality is measured by hand with `evals/`; for the deployed
  service, see [evaluation](evaluation.md).
- **UI and API contract.** The two travel in different images. `tests/test_contract.py` compares
  [`contract/web-consumed-routes.json`](contract/web-consumed-routes.json) with `web/src/api/client.ts` and with the OpenAPI
  schema, so a renamed route fails here.
- **Secrets.** Provider keys and the service token never reach GitHub. They live in `.env` on the server.
