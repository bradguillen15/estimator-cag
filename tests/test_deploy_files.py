"""Production files (session 15 live), without Docker: Caddy is the only door, images are pulled, the site has a password."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


class _ComposeLoader(yaml.SafeLoader):
    """Understands compose's ``!reset`` (the merged value is removed)."""


_ComposeLoader.add_constructor("!reset", lambda loader, node: "RESET")
PROD = yaml.load((ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8"), Loader=_ComposeLoader)["services"]  # noqa: S506


def test_only_caddy_publishes_ports() -> None:
    assert {name for name, spec in PROD.items() if spec.get("ports", "RESET") != "RESET"} == {"caddy"}
    assert PROD["gateway"]["ports"] == "RESET"  # without it compose would keep the base file's 3000:80


def test_images_are_pulled_by_tag_and_never_built() -> None:
    for name in ("gateway", "ai-service"):
        assert PROD[name]["build"] == "RESET"
        assert PROD[name]["image"].startswith("ghcr.io/") and "${IMAGE_TAG:?" in PROD[name]["image"]


def test_the_public_site_needs_a_password_except_for_liveness() -> None:
    caddyfile = (ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    assert "@private not path /health\n" in caddyfile and "basic_auth @private" in caddyfile
    assert ":?" in PROD["caddy"]["environment"]["BASIC_AUTH_HASH"]


def test_every_variable_of_the_override_is_in_the_template() -> None:
    template = (ROOT / "deploy" / "prod.env.example").read_text(encoding="utf-8")
    for name in ("APP_DOMAIN", "IMAGE_OWNER", "IMAGE_TAG", "BASIC_AUTH_USER", "BASIC_AUTH_HASH", "AI_SERVICE_TOKEN"):
        assert f"\n{name}=" in template


def test_the_corpus_volume_keeps_its_name() -> None:
    assert "COMPOSE_PROJECT_NAME=estimator\n" in (ROOT / "deploy" / "estimator.service").read_text(encoding="utf-8")


def test_readiness_is_not_public() -> None:
    template = (ROOT / "gateway" / "nginx.conf.template").read_text(encoding="utf-8")
    block = template.split("location = /health/ready {")[1].split("}")[0]
    assert "return 404;" in block and template.index("location = /health/ready") < template.index("proxy_pass")
