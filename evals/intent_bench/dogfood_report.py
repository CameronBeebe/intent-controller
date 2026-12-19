"""Read-only analyzer for intent-dogfood dispatch ledgers.

Reads a ledger.jsonl produced by evals/intent_bench/dispatch_worker.py (one JSON
row per arm per run) and prints paired A-vs-<arm> stats: total cost, average
wall time, continuations, protocol repairs, and a per-model breakdown.

The analyzer never writes: it only reads the ledger and prints. Pure stdlib.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_LEDGER = "/Users/sciphi/.hermes/intent-dogfood/ledger.jsonl"


# ---------------------------------------------------------------- loading


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read a ledger.jsonl into a list of row dicts (blank lines skipped)."""
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"ledger not found: {p}")
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"ledger line {lineno} is not valid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"ledger line {lineno} is not a JSON object")
        rows.append(row)
    return rows


def _num(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = row.get(key)
    return default if v is None else float(v)


def _intent(row: dict[str, Any]) -> dict[str, Any]:
    im = row.get("intent")
    return im if isinstance(im, dict) else {}


def _continuations(row: dict[str, Any]) -> float:
    return _num(_intent(row), "continuations")


def _repairs(row: dict[str, Any]) -> float:
    return _num(_intent(row), "protocol_repairs")


def _safe_mean(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return round(statistics.fmean(vals), 2)


def _fmt(x: float | None, unit: str = "", digits: int = 2) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}{unit}"


# ---------------------------------------------------------------- grouping


def rows_by_arm(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("arm") or "?")].append(row)
    return dict(grouped)


def _verify_counts(rows: list[dict[str, Any]]) -> tuple[int, int, float | None]:
    """(passed, total, pass_rate) over rows whose ``verify`` field is a dict."""
    ver_rows = [r for r in rows if isinstance(r.get("verify"), dict)]
    passed = sum(1 for r in ver_rows if r["verify"].get("passed"))
    total = len(ver_rows)
    rate = round(passed / total, 4) if total else None
    return passed, total, rate


def _fmt_rate(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.4f}"


def arm_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one arm's rows into a stats dict."""
    costs = [_num(r, "cost_usd") for r in rows]
    walls = [_num(r, "wall_seconds") for r in rows if r.get("wall_seconds") is not None]
    apis = [_num(r, "api_calls") for r in rows if r.get("api_calls") is not None]
    conts = [_continuations(r) for r in rows if _intent(r)]
    reps = [_repairs(r) for r in rows if _intent(r)]
    models: Counter[str] = Counter(str(r.get("actor_model")) for r in rows)
    ver_passed, ver_total, ver_rate = _verify_counts(rows)
    return {
        "count": len(rows),
        "failed": sum(1 for r in rows if r.get("failed")),
        "total_cost": round(sum(costs), 6),
        "avg_wall": _safe_mean(walls),
        "total_wall": round(sum(walls), 2),
        "avg_api_calls": _safe_mean(apis),
        "total_continuations": round(sum(conts), 2),
        "avg_continuations": _safe_mean(conts),
        "total_repairs": round(sum(reps), 2),
        "avg_repairs": _safe_mean(reps),
        "models": dict(models),
        "verify_passed": ver_passed,
        "verify_total": ver_total,
        "verify_pass_rate": ver_rate,
    }


def pair_tasks(
    rows: list[dict[str, Any]], base_arm: str = "A"
) -> dict[str, dict[str, dict[str, Any]]]:
    """Group rows by task_id -> {arm: row}; only tasks with a base-arm row."""
    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        task = str(row.get("task_id") or "?")
        arm = str(row.get("arm") or "?")
        by_task[task][arm] = row
    return {t: arms for t, arms in by_task.items() if base_arm in arms}


def paired_stats(
    rows: list[dict[str, Any]], base_arm: str = "A"
) -> list[dict[str, Any]]:
    """Per-task pairs of base arm vs each other arm sharing the task."""
    pairs: list[dict[str, Any]] = []
    tasks = pair_tasks(rows, base_arm)
    for task, arms in sorted(tasks.items()):
        base_row = arms[base_arm]
        for arm, row in arms.items():
            if arm == base_arm:
                continue
            pairs.append(
                {
                    "task_id": task,
                    "base_arm": base_arm,
                    "arm": arm,
                    "base_cost": _num(base_row, "cost_usd"),
                    "arm_cost": _num(row, "cost_usd"),
                    "cost_delta": round(_num(row, "cost_usd") - _num(base_row, "cost_usd"), 6),
                    "base_wall": base_row.get("wall_seconds"),
                    "arm_wall": row.get("wall_seconds"),
                    "wall_delta": (
                        round(float(row["wall_seconds"]) - float(base_row["wall_seconds"]), 2)
                        if row.get("wall_seconds") is not None and base_row.get("wall_seconds") is not None
                        else None
                    ),
                    "base_failed": bool(base_row.get("failed")),
                    "arm_failed": bool(row.get("failed")),
                }
            )
    return pairs


# ---------------------------------------------------------------- rendering


def _model_breakdown(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_model[str(row.get("actor_model") or "?")].append(row)
    out = []
    for model, mrows in sorted(by_model.items()):
        costs = [_num(r, "cost_usd") for r in mrows]
        walls = [_num(r, "wall_seconds") for r in mrows if r.get("wall_seconds") is not None]
        arms = sorted({str(r.get("arm")) for r in mrows})
        out.append(
            {
                "model": model,
                "rows": len(mrows),
                "arms": ",".join(arms),
                "total_cost": round(sum(costs), 6),
                "avg_wall": _safe_mean(walls),
            }
        )
    return out


def _md_cell(value: Any) -> str:
    """Escape a value for a GitHub-flavored markdown table cell."""
    text = str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _md_table(headers: list[str], body: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(_md_cell(c) for c in row) + " |")
    return lines


def render_markdown(rows: list[dict[str, Any]], base_arm: str = "A") -> str:
    """Render the report as GitHub-flavored markdown tables."""
    arms = rows_by_arm(rows)
    lines: list[str] = [
        "# Dogfood report",
        "",
        f"Ledger rows: **{len(rows)}** · Arms: {', '.join(sorted(arms)) or 'none'}",
        "",
        "## Per-arm totals",
        "",
    ]
    body: list[list[str]] = []
    for arm in sorted(arms):
        s = arm_stats(arms[arm])
        im_known = any(isinstance(r.get("intent"), dict) for r in arms[arm])
        conts = (
            f"{s['total_continuations']:.1f} / {_fmt(s['avg_continuations'])}" if im_known else "n/a"
        )
        reps = (
            f"{s['total_repairs']:.1f} / {_fmt(s['avg_repairs'])}" if im_known else "n/a"
        )
        body.append(
            [
                arm,
                str(s["count"]),
                str(s["failed"]),
                f"${s['total_cost']:.6f}",
                _fmt(s["avg_wall"], "s"),
                _fmt(s["avg_api_calls"]),
                conts,
                reps,
                str(s["verify_passed"]),
                str(s["verify_total"]),
                _fmt_rate(s["verify_pass_rate"]),
            ]
        )
    lines += _md_table(
        ["Arm", "Rows", "Failed", "Cost", "Avg wall", "Avg API calls",
         "Continuations (tot/avg)", "Repairs (tot/avg)",
         "Verify passed", "Verify total", "Verify pass rate"],
        body,
    )

    pairs = paired_stats(rows, base_arm)
    if pairs:
        lines += ["", f"## Paired deltas ({base_arm} vs other arms, per task)", ""]
        pbody: list[list[str]] = []
        for p in pairs:
            pbody.append(
                [
                    p["task_id"],
                    p["arm"],
                    f"${p['base_cost']:.6f}",
                    f"${p['arm_cost']:.6f}",
                    f"${p['cost_delta']:+.6f}",
                    _fmt(p["base_wall"], "s"),
                    _fmt(p["arm_wall"], "s"),
                    f"{p['wall_delta']:+.2f}s" if p["wall_delta"] is not None else "n/a",
                    f"{p['base_failed']} → {p['arm_failed']}",
                ]
            )
        lines += _md_table(
            ["Task", "Arm", f"{base_arm} cost", "Arm cost", "Δ cost",
             f"{base_arm} wall", "Arm wall", "Δ wall", f"Failed ({base_arm} → arm)"],
            pbody,
        )
        by_other: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in pairs:
            by_other[p["arm"]].append(p)
        lines += ["", "## Paired aggregates", ""]
        abody: list[list[str]] = []
        for arm, ps in sorted(by_other.items()):
            dc = [p["cost_delta"] for p in ps]
            dw = [p["wall_delta"] for p in ps if p["wall_delta"] is not None]
            abody.append(
                [
                    arm,
                    str(len(ps)),
                    f"${statistics.fmean(dc):+.6f}",
                    f"{_safe_mean(dw):+.2f}s" if _safe_mean(dw) is not None else "n/a",
                ]
            )
        lines += _md_table(["Arm", "n", "Mean Δ cost", "Mean Δ wall"], abody)

    models = _model_breakdown(rows)
    lines += ["", "## Per-model breakdown", ""]
    mbody: list[list[str]] = [
        [m["model"], str(m["rows"]), m["arms"], f"${m['total_cost']:.6f}", _fmt(m["avg_wall"], "s")]
        for m in models
    ]
    lines += _md_table(["Model", "Rows", "Arms", "Cost", "Avg wall"], mbody)
    return "\n".join(lines) + "\n"


def render_report(rows: list[dict[str, Any]], base_arm: str = "A") -> str:
    lines: list[str] = []
    arms = rows_by_arm(rows)
    lines.append(f"ledger rows: {len(rows)}  arms: {', '.join(sorted(arms)) or 'none'}")

    lines.append("")
    lines.append("== per-arm totals ==")
    for arm in sorted(arms):
        s = arm_stats(arms[arm])
        im_known = any(isinstance(r.get("intent"), dict) for r in arms[arm])
        lines.append(
            f"{arm:12s} rows={s['count']} failed={s['failed']} "
            f"cost=${s['total_cost']:.6f} avg_wall={_fmt(s['avg_wall'], 's')} "
            f"avg_api={_fmt(s['avg_api_calls'])}"
        )
        if im_known:
            lines.append(
                f"{'':12s}   continuations total={s['total_continuations']:.1f} "
                f"avg={_fmt(s['avg_continuations'])}  repairs total={s['total_repairs']:.1f} "
                f"avg={_fmt(s['avg_repairs'])}"
            )
        else:
            lines.append(f"{'':12s}   continuations/repairs: n/a (no intent meta)")
        lines.append(
            f"{'':12s}   verify_passed={s['verify_passed']} verify_total={s['verify_total']} "
            f"verify_pass_rate={_fmt_rate(s['verify_pass_rate'])}"
        )

    pairs = paired_stats(rows, base_arm)
    if pairs:
        lines.append("")
        lines.append(f"== paired {base_arm} vs other arms (per task) ==")
        for p in pairs:
            lines.append(
                f"{p['task_id']}: {base_arm} ${p['base_cost']:.6f}/{_fmt(p['base_wall'], 's')}"
                f" vs {p['arm']} ${p['arm_cost']:.6f}/{_fmt(p['arm_wall'], 's')}"
                f"  delta cost=${p['cost_delta']:+.6f} wall={_fmt(p['wall_delta'], 's')}"
                f"  failed {base_arm}={p['base_failed']} {p['arm']}={p['arm_failed']}"
            )
        by_other: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in pairs:
            by_other[p["arm"]].append(p)
        lines.append("")
        lines.append("== paired aggregates ==")
        for arm, ps in sorted(by_other.items()):
            dc = [p["cost_delta"] for p in ps]
            dw = [p["wall_delta"] for p in ps if p["wall_delta"] is not None]
            lines.append(
                f"{base_arm} vs {arm}: n={len(ps)} mean_delta_cost=${statistics.fmean(dc):+.6f}"
                f" mean_delta_wall={_fmt(_safe_mean(dw), 's')}"
            )

    models = _model_breakdown(rows)
    lines.append("")
    lines.append("== per-model breakdown ==")
    for m in models:
        lines.append(
            f"{m['model']}: rows={m['rows']} arms={m['arms']} "
            f"cost=${m['total_cost']:.6f} avg_wall={_fmt(m['avg_wall'], 's')}"
        )
    return "\n".join(lines) + "\n"


def report_payload(rows: list[dict[str, Any]], base_arm: str = "A") -> dict[str, Any]:
    """Machine-readable report: arms stats, pairs, paired aggregates, models."""
    arms = rows_by_arm(rows)
    pairs = paired_stats(rows, base_arm)
    by_other: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by_other[p["arm"]].append(p)
    aggregates = {}
    for arm, ps in by_other.items():
        dc = [p["cost_delta"] for p in ps]
        dw = [p["wall_delta"] for p in ps if p["wall_delta"] is not None]
        aggregates[arm] = {
            "n": len(ps),
            "mean_delta_cost": round(statistics.fmean(dc), 6),
            "mean_delta_wall": _safe_mean(dw),
        }
    return {
        "rows": len(rows),
        "arms": {arm: arm_stats(arms[arm]) for arm in sorted(arms)},
        "pairs": pairs,
        "paired_aggregates": aggregates,
        "models": _model_breakdown(rows),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze a dogfood dispatch ledger (read-only).")
    ap.add_argument("--ledger", default=DEFAULT_LEDGER, help="path to ledger.jsonl")
    ap.add_argument("--base-arm", default="A", help="baseline arm for pairing (default: A)")
    ap.add_argument("--json", action="store_true", help="emit the report as JSON instead of text")
    ap.add_argument("--markdown", action="store_true", help="emit the report as GitHub-flavored markdown tables")
    args = ap.parse_args(argv)
    if args.json and args.markdown:
        print("error: --json and --markdown are mutually exclusive", file=sys.stderr)
        return 2
    try:
        rows = load_rows(args.ledger)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report_payload(rows, args.base_arm), indent=2, default=str))
        return 0
    if args.markdown:
        print(render_markdown(rows, args.base_arm), end="")
        return 0
    print(render_report(rows, args.base_arm), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
