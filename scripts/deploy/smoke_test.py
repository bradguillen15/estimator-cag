"""Post-deploy smoke test: is the deployed stack alive and closed where it must be? Standard library only.

Never part of CI. Free by default; ``--estimate`` adds one BILLED estimate, the only check that covers the LLM.

    python scripts/deploy/smoke_test.py --base-url http://localhost:3000    # your own local Postgres or API also count as open ports
    SMOKE_USER=... SMOKE_PASSWORD=... python scripts/deploy/smoke_test.py --base-url https://estimator.example.com
"""

import argparse
import base64
import json
import os
import socket
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from urllib.parse import urlsplit

PRIVATE_PORTS = (8000, 5432, 5433, 6379)  # AI service, Postgres, Redis
ESTIMATE = {
    "description": "Online store with a product catalog, a cart and card payments.",
    "project_type": "web_saas",
    "detail_level": "summary",
    "output_format": "phases_table",
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def request(url: str, *, auth: str | None = None, body: dict[str, str] | None = None, timeout: float = 15) -> tuple[int, str]:
    """``(status, body)``; an HTTP error or a redirect is an answer, not an exception."""
    headers = {"Content-Type": "application/json"} if body else {}
    if auth:
        headers["Authorization"] = "Basic " + base64.b64encode(auth.encode()).decode()
    data = json.dumps(body).encode() if body else None
    try:
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as response:
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace")


def is_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=3):
            return True
    except OSError:
        return False


def build_checks(base: str, auth: str | None, estimate: bool) -> list[tuple[str, Callable[[], bool]]]:
    url = urlsplit(base)
    host = url.hostname or ""
    checks: list[tuple[str, Callable[[], bool]]] = [
        ("the AI service answers through the gateway", lambda: json.loads(request(f"{base}/health")[1]) == {"status": "ok"}),
        ("the UI loads", lambda: '<div id="root">' in request(f"{base}/", auth=auth)[1]),
        ("the gateway sends the service token", lambda: request(f"{base}/api/v1/sessions", auth=auth)[0] == 200),
        ("the readiness probe is not public", lambda: request(f"{base}/health/ready", auth=auth)[0] == 404),
    ]
    checks += [(f"port {port} is closed", lambda port=port: not is_open(host, port)) for port in PRIVATE_PORTS]
    if url.scheme == "https":
        checks += [
            ("HTTP redirects to HTTPS", lambda: request(f"http://{host}/")[0] in (301, 308)),
            ("the site asks for the password", lambda: request(f"{base}/api/v1/sessions")[0] == 401),
            ("port 3000 is closed", lambda: not is_open(host, 3000)),
        ]
    if estimate:
        checks.append(
            ("an estimate works (BILLED)", lambda: request(f"{base}/api/v1/estimate", auth=auth, body=ESTIMATE, timeout=300)[0] == 200)
        )
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--estimate", action="store_true", help="also run one BILLED estimate")
    args = parser.parse_args()
    user = os.environ.get("SMOKE_USER")
    auth = f"{user}:{os.environ.get('SMOKE_PASSWORD', '')}" if user else None

    failed = 0
    for name, check in build_checks(args.base_url.rstrip("/"), auth, args.estimate):
        try:
            ok, detail = check(), ""
        except Exception as error:  # noqa: BLE001 - one broken check must not hide the others.
            ok, detail = False, f" ({type(error).__name__})"
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}{detail}")
    print("Everything answers." if not failed else f"{failed} check(s) failed. See docs/runbooks/ai-service-down.md")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
