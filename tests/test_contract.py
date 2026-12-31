"""UI <-> API contract: the two are built into different images, so a renamed route must fail here and not in production."""

import json
import re
from pathlib import Path

from app.main import app

ROOT = Path(__file__).resolve().parent.parent
ROUTES = json.loads((ROOT / "docs/contract/web-consumed-routes.json").read_text(encoding="utf-8"))["routes"]


def test_the_api_serves_every_route_the_ui_calls() -> None:
    paths = app.openapi()["paths"]
    missing = [f"{r['method']} {r['path']}" for r in ROUTES if r["method"].lower() not in paths.get(r["path"], {})]
    assert missing == []


def test_the_contract_lists_every_path_the_client_uses() -> None:
    client = (ROOT / "web/src/api/client.ts").read_text(encoding="utf-8")
    called = {f"/{path}" for path in re.findall(r"[`'](?:\$\{API_BASE\})?/((?:api|health)[^`']*)[`']", client)}
    actions = set(re.findall(r"postSessionTurn\('([^']+)'", client))
    called = {re.sub(r"\$\{encodeURIComponent\(sessionId\)\}", "{session_id}", path) for path in called}
    expanded = {path.replace("${action}", action) for path in called for action in (actions if "${action}" in path else {""})}
    assert expanded == {route["path"] for route in ROUTES}
