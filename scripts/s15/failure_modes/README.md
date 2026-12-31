# Session 15 failure modes

What breaks when the stack is first put in containers. Each file is a minimal fixture with the defect inside and the reason
at the top. None of them is used by the app; `tests/test_container_failure_modes.py` checks that the defect is still there
and that the real files do not have it.

| # | File | Symptom | Cause |
|---|---|---|---|
| 1 | `01-image-does-not-build.Dockerfile` | `"/estimator-cag/uv.lock": not found` | Paths written for another build context, and the source copied before the dependencies |
| 2 | `02-wrong-boot-order.yml` | The API fails on the first `up` and works on the second | `depends_on` as a list waits for the container, not for the service to be ready |
| 3 | `03-localhost-vs-service-name.yml` | `Connection refused` to Postgres, although it is up | Inside a container, `localhost` is that same container |
| 4 | `04-ports-leak.yml` | Everything works, and that is the problem | A `ports:` on the AI service lets callers skip the gateway |
| 5 | `05-token-mismatch.env` | 401 on every call with a healthy stack | The gateway and the AI service hold different tokens |

1 fails at build time, 2 and 3 at boot. 4 and 5 are the dangerous ones: the stack looks healthy.
