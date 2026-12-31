"""CLI: latency, cost and error rate of the running service, read from its JSON logs. Free: no calls, no collector.

    docker compose logs --no-log-prefix ai-service | uv run python -m evals.deployed.dashboard --html dashboard.html

It only reads ``request_completed``, the event ``app/request_metrics.py`` emits once per HTTP request (health probes
excluded). The service writes JSON only with ``APP_ENV=production`` and ``LOG_LEVEL`` at ``INFO`` or lower.
"""

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from html import escape
from pathlib import Path
from typing import Any

from evals.deployed.scoring import percentile

EVENT = "request_completed"
_CHART_REQUESTS = 60


def parse_events(lines: Iterable[str]) -> list[dict[str, Any]]:
    """The events in a log stream; anything else in it (uvicorn lines, tracebacks, compose prefixes) is skipped."""
    events = []
    for line in lines:
        start = line.find("{")
        if start == -1 or EVENT not in line:
            continue
        try:
            record = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("msg") == EVENT:
            events.append(record)
    return events


def _row(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    latencies = [event["latency_ms"] for event in events]
    failed = sum(event["failed"] for event in events)
    cost = sum(event["cost_usd"] for event in events)
    return {
        "requests": len(events),
        "failed": failed,
        "error_rate": failed / len(events) if events else 0.0,
        "latency_mean_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "latency_p95_ms": percentile(latencies, 95) or 0.0,
        "cost_per_request_usd": cost / len(events) if events else 0.0,
        "cost_total_usd": cost,
        "llm_calls": sum(event["llm_calls"] for event in events),
        "calls_without_cost": sum(event["calls_without_cost"] for event in events),
        "tokens": sum(event["tokens_in"] + event["tokens_out"] + event["embedding_tokens"] for event in events),
    }


def aggregate(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_route: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_route[f"{event['method']} {event['route']}"].append(event)
    routes = {route: _row(rows) for route, rows in by_route.items()}
    return {
        "from": events[0].get("timestamp") if events else None,
        "to": events[-1].get("timestamp") if events else None,
        "overall": _row(events),
        "by_route": dict(sorted(routes.items(), key=lambda item: -item[1]["requests"])),
        "last_requests": [
            {"route": f"{e['method']} {e['route']}", "latency_ms": e["latency_ms"], "status": e["status"], "failed": e["failed"]}
            for e in events[-_CHART_REQUESTS:]
        ],
    }


def _seconds(milliseconds: float) -> str:
    return f"{milliseconds / 1000:.2f} s"


def _usd(value: float) -> str:
    """More decimals for tiny amounts: a cheap call must not look free."""
    return f"${value:.6f}" if 0 < value < 0.001 else f"${value:.4f}"


def _missing_cost(row: dict[str, Any]) -> str:
    return f"; {row['calls_without_cost']} call(s) reported no usage, so the real cost is higher" if row["calls_without_cost"] else ""


def render_text(report: dict[str, Any]) -> str:
    total = report["overall"]
    lines = [
        f"requests        {total['requests']}",
        f"error rate      {total['error_rate']:.1%} ({total['failed']} failed)",
        f"latency         mean {_seconds(total['latency_mean_ms'])}, p95 {_seconds(total['latency_p95_ms'])}",
        f"cost / request  {_usd(total['cost_per_request_usd'])}",
        f"cost total      {_usd(total['cost_total_usd'])} ({total['tokens']:,} tokens, {total['llm_calls']} LLM calls{_missing_cost(total)})",
        "",
        f"{'route':<48} {'reqs':>5} {'errors':>7} {'mean':>9} {'p95':>9} {'$/req':>10}",
    ]
    lines += [
        f"{route:<48} {row['requests']:>5} {row['error_rate']:>7.0%} {_seconds(row['latency_mean_ms']):>9} "
        f"{_seconds(row['latency_p95_ms']):>9} {_usd(row['cost_per_request_usd']):>10}"
        for route, row in report["by_route"].items()
    ]
    return "\n".join(lines)


def _chart(requests: Sequence[dict[str, Any]]) -> str:
    """One bar per request, oldest first. A failure also carries a cross, so it is never color alone."""
    width, height, slot = 720, 120, 720 / _CHART_REQUESTS
    peak = max(request["latency_ms"] for request in requests) or 1
    bars = []
    for index, request in enumerate(requests):
        size = max(2.0, request["latency_ms"] / peak * height)
        x, kind = index * slot, "bad" if request["failed"] else "bar"
        outcome = f"{request['status']}, failed" if request["failed"] else str(request["status"])
        tooltip = escape(f"{request['route']}: {_seconds(request['latency_ms'])} ({outcome})")
        cross = f'<text x="{x + slot / 2:.1f}" y="{height - size + 10:.1f}">✕</text>' if request["failed"] else ""
        bars.append(
            f'<g><title>{tooltip}</title><rect class="hit" x="{x:.1f}" y="0" width="{slot:.1f}" height="{height + 14}"/>'
            f'<rect class="{kind}" x="{x + 1:.1f}" y="{height - size + 14:.1f}" width="{slot - 2:.1f}" height="{size:.1f}" rx="2"/>{cross}</g>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height + 14}" role="img" aria-label="Latency of the last {len(requests)} requests">'
        f'{"".join(bars)}</svg><p class="note">Tallest bar: {_seconds(peak)}. ✕ marks a failed request.</p>'
    )


_CSS = """
:root{--surface:#ffffff;--page:#f7f7f7;--ink:#191919;--muted:#666666;--line:#e7e7e7;--bar:#257de0;--bad:#dc3c3d}
@media (prefers-color-scheme:dark){:root{--surface:#191919;--page:#101010;--ink:#efefef;--muted:#9c9c9c;--line:#303030;--bar:#338ced}}
*{box-sizing:border-box}body{margin:0;padding:32px 16px;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:920px;margin:auto}h1{font-size:22px;margin:0}h2{font-size:16px;margin:32px 0 8px}.note{color:var(--muted);font-size:13px;margin:4px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-top:24px}
.tile,.panel{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:16px}.tile b{display:block;font-size:26px}
.panel{overflow-x:auto}svg{display:block;width:100%}.bar{fill:var(--bar)}.bad{fill:var(--bad)}.hit{fill:transparent}g:hover .bar,g:hover .bad{opacity:.7}
svg text{fill:var(--ink);font-size:10px;text-anchor:middle}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:8px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-weight:500}th:first-child,td:first-child{text-align:left}
"""


def render_html(report: dict[str, Any]) -> str:
    """Self-contained page (no scripts, no external files). Everything read from the logs is escaped."""
    total = report["overall"]
    tiles = [
        ("Requests", f"{total['requests']}", f"{total['llm_calls']} LLM calls"),
        ("Error rate", f"{total['error_rate']:.1%}", f"{total['failed']} failed"),
        ("Latency p95", _seconds(total["latency_p95_ms"]), f"mean {_seconds(total['latency_mean_ms'])}"),
        ("Cost per request", f"{_usd(total['cost_per_request_usd'])}", f"{_usd(total['cost_total_usd'])} in total"),
    ]
    tile_html = "".join(f'<div class="tile">{name}<b>{value}</b><span class="note">{note}</span></div>' for name, value, note in tiles)
    rows = "".join(
        f"<tr><td>{escape(route)}</td><td>{row['requests']}</td><td>{row['error_rate']:.0%}</td><td>{_seconds(row['latency_mean_ms'])}</td>"
        f"<td>{_seconds(row['latency_p95_ms'])}</td><td>{_usd(row['cost_per_request_usd'])}</td><td>{row['tokens']:,}</td></tr>"
        for route, row in report["by_route"].items()
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Estimator: service dashboard</title><style>{_CSS}</style></head><body><main><h1>Estimator: service dashboard</h1>"
        f'<p class="note">{escape(str(report["from"])[:19])} to {escape(str(report["to"])[:19])} UTC. Health probes excluded{_missing_cost(total)}.</p>'
        f'<div class="tiles">{tile_html}</div><h2>Latency of the last {len(report["last_requests"])} requests</h2>'
        f'<div class="panel">{_chart(report["last_requests"])}</div><h2>By route</h2><div class="panel"><table><thead><tr><th>Route</th>'
        f"<th>Requests</th><th>Errors</th><th>Mean</th><th>p95</th><th>$ / request</th><th>Tokens</th></tr></thead><tbody>{rows}</tbody>"
        "</table></div></main></body></html>\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.deployed.dashboard", description="Service dashboard from its JSON logs (free).")
    parser.add_argument("--log-file", type=Path, help="Log file (default: standard input).")
    parser.add_argument("--html", type=Path, help="Also write a self-contained HTML page.")
    parser.add_argument("--json", type=Path, help="Also write the figures as JSON.")
    args = parser.parse_args(argv)

    if args.log_file:
        with args.log_file.open(encoding="utf-8", errors="replace") as lines:
            events = parse_events(lines)
    else:
        events = parse_events(sys.stdin)
    if not events:
        print(f"No {EVENT} events: the service needs APP_ENV=production, LOG_LEVEL=INFO and some traffic.", file=sys.stderr)
        return 1
    report = aggregate(events)
    print(render_text(report))
    if args.html:
        args.html.write_text(render_html(report), encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
