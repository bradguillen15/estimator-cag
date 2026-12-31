#!/usr/bin/env bash
# Export the Postgres database (schema, data and Alembic version) so a new server does not pay the embeddings again.
#   bash scripts/deploy/dump_corpus.sh [backups/corpus.dump]
set -euo pipefail

COMPOSE_FILES="${COMPOSE_FILES:--f docker-compose.yml}"
OUT="${1:-backups/corpus-$(date +%Y%m%d-%H%M%S).dump}"
mkdir -p "$(dirname "$OUT")"

# Written to a temporary name first: a failed dump never looks like a good one.
# shellcheck disable=SC2086
docker compose $COMPOSE_FILES exec -T estimator-postgres \
  pg_dump -U estimator -d estimator -Fc --no-owner --no-privileges > "$OUT.partial"
mv "$OUT.partial" "$OUT"
echo "Dumped to $OUT ($(du -h "$OUT" | cut -f1))"
