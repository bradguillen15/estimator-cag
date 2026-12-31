#!/usr/bin/env bash
# Restore a dump made by dump_corpus.sh. It REPLACES the current database (jobs, corpus and paused graph runs).
#   bash scripts/deploy/restore_corpus.sh /tmp/corpus.dump --yes
set -euo pipefail

DUMP="${1:?usage: restore_corpus.sh <file.dump> --yes}"
COMPOSE_FILES="${COMPOSE_FILES:--f docker-compose.yml -f docker-compose.prod.yml}"
[ -f "$DUMP" ] || { echo "No such file: $DUMP" >&2; exit 1; }
[ "${2:-}" = "--yes" ] || { echo "This replaces the current database. Run it again with --yes." >&2; exit 1; }

# One transaction: if anything fails, the previous data stays as it was.
# shellcheck disable=SC2086
docker compose $COMPOSE_FILES exec -T estimator-postgres \
  pg_restore -U estimator -d estimator --clean --if-exists --no-owner --single-transaction < "$DUMP"
# shellcheck disable=SC2086
docker compose $COMPOSE_FILES exec -T estimator-postgres psql -U estimator -d estimator -c \
  "SELECT (SELECT count(*) FROM documents) AS documents, (SELECT count(*) FROM chunks) AS chunks"
