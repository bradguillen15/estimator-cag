"""Compose-shape checks (no Docker needed): only the gateway publishes a host port; the dev override opens the data stores."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def test_only_the_gateway_publishes_ports() -> None:
    services = _load("docker-compose.yml")["services"]
    assert services["gateway"]["ports"] == ["3000:80"]
    assert {name for name, spec in services.items() if "ports" in spec} == {"gateway"}


def test_ai_service_is_internal_and_wired_to_the_stack() -> None:
    ai = _load("docker-compose.yml")["services"]["ai-service"]
    assert "ports" not in ai
    assert ai["env_file"] == ".env"
    assert ai["environment"]["REDIS_URL"] == "redis://redis:6379/0"
    assert "@estimator-postgres:5432/" in ai["environment"]["DATABASE_URL"]
    assert ai["environment"]["AI_SERVICE_TOKEN"].startswith("${AI_SERVICE_TOKEN")
    assert ai["depends_on"]["estimator-postgres"]["condition"] == "service_healthy"


def test_gateway_waits_for_a_healthy_ai_service() -> None:
    gateway = _load("docker-compose.yml")["services"]["gateway"]
    assert gateway["depends_on"]["ai-service"]["condition"] == "service_healthy"
    assert gateway["build"] == {"context": ".", "dockerfile": "gateway/Dockerfile"}


def test_volume_names_are_kept_so_the_corpus_survives() -> None:
    assert set(_load("docker-compose.yml")["volumes"]) == {"redis-data", "estimator_postgres_data"}


def test_dev_override_publishes_only_the_data_stores() -> None:
    services = _load("docker-compose.dev.yml")["services"]
    assert services["redis"]["ports"] == ["6379:6379"]
    assert services["estimator-postgres"]["ports"] == ["5433:5432"]
    assert "gateway" not in services and "ai-service" not in services


def test_gateway_template_injects_the_token_and_proxies_every_api_prefix() -> None:
    template = (ROOT / "gateway" / "nginx.conf.template").read_text(encoding="utf-8")
    assert 'proxy_set_header X-Service-Token "${AI_SERVICE_TOKEN}";' in template
    assert "proxy_buffering off;" in template
    for prefix in ("api/", "health", "docs", "openapi", "embeddings", "search", "estimate"):
        assert prefix in template


@pytest.mark.parametrize("flag", ["AI_SERVICE_TOKEN"])
def test_gateway_dockerfile_restricts_envsubst(flag: str) -> None:
    assert f"NGINX_ENVSUBST_FILTER={flag}" in (ROOT / "gateway" / "Dockerfile").read_text(encoding="utf-8")
