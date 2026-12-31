#!/usr/bin/env bash
# Runs ON the server: switch the stack to the images of one commit. Also the rollback, with an older SHA.
#   bash scripts/deploy/remote_deploy.sh <commit-sha>
set -euo pipefail

# In a function, so bash reads it whole before running it (CI pipes this file through ssh).
main() {
  SHA="${1:?usage: remote_deploy.sh <commit-sha>}"
  cd "${APP_DIR:-/opt/estimator}"
  export COMPOSE_PROJECT_NAME=estimator IMAGE_TAG="$SHA"
  compose() { docker compose -f docker-compose.yml -f docker-compose.prod.yml "$@"; }

  # Compose files and Caddyfile of that commit; the code itself travels inside the images.
  git fetch --quiet origin
  git checkout --quiet --detach "$SHA"

  compose pull --quiet
  compose up -d --remove-orphans --wait --wait-timeout 300

  # Only after the new version is healthy, so a reboot starts it again.
  if grep -q '^IMAGE_TAG=' .env; then sed -i "s/^IMAGE_TAG=.*/IMAGE_TAG=$SHA/" .env; else echo "IMAGE_TAG=$SHA" >> .env; fi

  # Every deploy leaves its images behind; a full disk takes Postgres down first.
  docker image prune -af --filter "until=168h" >/dev/null
}

main "$@"
