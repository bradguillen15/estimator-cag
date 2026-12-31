"""CLI: run the golden set over HTTP against a running service and save the report.

    uv run python -m evals.deployed.run --base-url http://localhost:8000 [--limit 1] [--case ID]

BILLED: every case is a real LLM call plus embeddings, paid by the service under test. Never part of pytest or CI.
Credentials come from the environment only: ``AI_SERVICE_TOKEN`` to call the API directly, or ``SMOKE_USER`` and
``SMOKE_PASSWORD`` to go through the public site (the gateway adds the service token itself).
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx

from evals.deployed.scoring import CaseResult, DeployedCase, load_golden_set, score_case, summarize

ENDPOINT = "/api/v1/estimate/rag"
REPORTS_DIR = Path(__file__).with_name("reports")


def build_client(base_url: str, timeout: float, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    token, user, password = (os.environ.get(name) for name in ("AI_SERVICE_TOKEN", "SMOKE_USER", "SMOKE_PASSWORD"))
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        headers={"X-Service-Token": token} if token else {},
        auth=(user, password) if user and password else None,
        timeout=timeout,
        transport=transport,
    )


def _redact(text: str) -> str:
    """Client errors can quote the header they rejected, credentials included."""
    for name in ("AI_SERVICE_TOKEN", "SMOKE_PASSWORD"):
        if value := os.environ.get(name, "").strip():
            text = text.replace(value, "***")
    return text


def run_case(client: httpx.Client, case: DeployedCase) -> CaseResult:
    started_at = perf_counter()
    status, body = 0, None
    try:
        response = client.post(ENDPOINT, json={"description": case.description})
        status, body = response.status_code, response.text
        body = response.json()
    except httpx.HTTPError as exc:  # one failing case must not abort a run that is already paid for
        body = _redact(f"{type(exc).__name__}: {exc}")
    except ValueError:
        pass  # not JSON (a proxy's error page): the text is the detail
    return score_case(case, status, body, (perf_counter() - started_at) * 1000)


def _show(value: Any, unit: str = "") -> str:
    if value is None:
        return "n/a (not measured)"
    if isinstance(value, bool):
        return "yes" if value else "NO"
    return f"{value:.0%}" if unit == "%" else f"{value:.1f}{unit}"


def format_summary(summary: dict[str, Any]) -> str:
    rows = [
        ("within_range_rate", "%"),
        ("mean_absolute_error_hours", " h"),
        ("abstention_correct", ""),
        ("citation_validity_rate", "%"),
        ("mean_latency_ms", " ms"),
        ("p95_latency_ms", " ms"),
    ]
    lines = [f"{name:<27} {_show(summary[name], unit)}" for name, unit in rows]
    return "\n".join([*lines, f"{summary['cases_passed']}/{summary['cases_total']} cases passed"])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.deployed.run", description="Golden set against a running service. BILLED: one estimate per case."
    )
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--case", help="Run only the case with this id.")
    parser.add_argument("--limit", type=int, help="Run only the first N cases.")
    parser.add_argument("--timeout", type=float, default=300, help="Seconds per case (default 300, like the gateway).")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR, help="Folder for report-<UTC>.json.")
    return parser


def main(argv: Sequence[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    args = _parser().parse_args(argv)
    if httpx.URL(args.base_url).userinfo:
        print("Credentials go in SMOKE_USER and SMOKE_PASSWORD, not in --base-url", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 1:
        print("--limit must be at least 1", file=sys.stderr)
        return 2
    cases = [case for case in load_golden_set() if args.case in (None, case.id)][: args.limit]
    if not cases:
        print(f"Unknown case id {args.case!r}", file=sys.stderr)
        return 2

    started_at = datetime.now(UTC)
    print(f"BILLED: {len(cases)} estimate(s) against {args.base_url}{ENDPOINT}")
    results: list[CaseResult] = []
    with build_client(args.base_url, args.timeout, transport) as client:
        for case in cases:
            result = run_case(client, case)
            results.append(result)
            print(f"{'PASS' if result.passed else 'FAIL'}  {case.id:<27} {result.detail}  ({result.latency_ms / 1000:.1f} s)", flush=True)

    summary = summarize(results)
    print("\n" + format_summary(summary))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"report-{started_at:%Y%m%dT%H%M%S}.json"
    report = {
        "started_at": started_at.isoformat(timespec="seconds"),
        "base_url": args.base_url,
        "endpoint": ENDPOINT,
        "summary": summary,
        "cases": [result.model_dump() for result in results],
    }
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"report: {path}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
