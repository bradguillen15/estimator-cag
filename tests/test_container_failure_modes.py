"""Session 15 fixtures: each one keeps its defect, and the real files do not have it."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "scripts" / "s15" / "failure_modes"


def _services(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["services"]


def _copies(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(("COPY", "RUN uv sync"))]


REAL = _services(ROOT / "docker-compose.yml")


def test_dependencies_are_installed_before_the_source() -> None:
    broken, real = _copies(FIXTURES / "01-image-does-not-build.Dockerfile"), _copies(ROOT / "Dockerfile")
    assert broken[0] == "COPY . ." and "estimator-cag/" in broken[1]
    assert real[0] == "COPY pyproject.toml uv.lock ./" and real[1].startswith("RUN uv sync")


def test_the_real_stack_waits_for_healthy_dependencies() -> None:
    assert isinstance(_services(FIXTURES / "02-wrong-boot-order.yml")["ai-service"]["depends_on"], list)
    for name, spec in REAL["ai-service"]["depends_on"].items():
        assert spec["condition"] == "service_healthy" and "healthcheck" in REAL[name]


def test_the_real_stack_uses_service_names() -> None:
    broken = _services(FIXTURES / "03-localhost-vs-service-name.yml")["ai-service"]["environment"]
    assert "localhost" in broken["DATABASE_URL"]
    assert "localhost" not in str(REAL["ai-service"]["environment"])


def test_the_real_ai_service_publishes_no_port() -> None:
    assert "ports" in _services(FIXTURES / "04-ports-leak.yml")["ai-service"]
    assert "ports" not in REAL["ai-service"]


def test_the_real_stack_has_one_token() -> None:
    lines = (FIXTURES / "05-token-mismatch.env").read_text(encoding="utf-8").splitlines()
    values = [line.split("=")[1] for line in lines if line and not line.startswith("#")]
    assert len(set(values)) == 2
    tokens = {REAL[name]["environment"]["AI_SERVICE_TOKEN"] for name in ("gateway", "ai-service")}
    assert len(tokens) == 1 and tokens.pop().startswith("${AI_SERVICE_TOKEN:?")
