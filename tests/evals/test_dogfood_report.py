"""Offline unit tests for evals/intent_bench/dogfood_report.py (read-only ledger analyzer)."""
from __future__ import annotations

import json

import pytest

from evals.intent_bench.dogfood_report import (
    arm_stats,
    load_rows,
    main,
    paired_stats,
    render_markdown,
    render_report,
    report_payload,
    rows_by_arm,
)


def _row(task: str, arm: str, **over) -> dict:
    row = {
        "task_id": task,
        "arm": arm,
        "actor_model": "m-default",
        "cost_usd": 1.0,
        "wall_seconds": 10.0,
        "api_calls": 2,
        "failed": False,
        "action_tool_calls": 1,
        "intent_tool_calls": 0,
        "intent": None,
        "completions": [],
    }
    row.update(over)
    return row


def _write_ledger(tmp_path, rows) -> str:
    p = tmp_path / "ledger.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(p)


def test_load_rows_reads_rows_and_skips_blanks(tmp_path):
    path = _write_ledger(tmp_path, [_row("t", "A"), _row("t", "D0-cascade")])
    p = tmp_path / "ledger.jsonl"
    p.write_text(json.dumps(_row("t", "A")) + "\n\n" + json.dumps(_row("t", "D0-cascade")) + "\n", encoding="utf-8")
    rows = load_rows(path)
    assert len(rows) == 2 and rows[0]["arm"] == "A" and rows[1]["arm"] == "D0-cascade"


def test_load_rows_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rows(tmp_path / "nope.jsonl")


def test_load_rows_bad_json_raises(tmp_path):
    p = tmp_path / "ledger.jsonl"
    p.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_rows(p)


def test_load_rows_non_object_raises(tmp_path):
    p = tmp_path / "ledger.jsonl"
    p.write_text("[1,2]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_rows(p)


def test_rows_by_arm_groups_by_arm():
    rows = [_row("t1", "A"), _row("t1", "D0-cascade"), _row("t2", "A")]
    grouped = rows_by_arm(rows)
    assert sorted(grouped) == ["A", "D0-cascade"]
    assert len(grouped["A"]) == 2 and len(grouped["D0-cascade"]) == 1


def test_arm_stats_aggregates_and_counts_failures():
    rows = [
        _row("t1", "A", cost_usd=0.5, wall_seconds=10.0, api_calls=2, failed=False),
        _row("t2", "A", cost_usd=0.5, wall_seconds=20.0, api_calls=4, failed=True),
    ]
    s = arm_stats(rows)
    assert s["count"] == 2 and s["failed"] == 1
    assert s["total_cost"] == pytest.approx(1.0)
    assert s["avg_wall"] == pytest.approx(15.0)
    assert s["avg_api_calls"] == pytest.approx(3.0)


def test_arm_stats_intent_meta_counts():
    rows = [
        _row("t1", "D0-cascade", intent={"continuations": 2, "protocol_repairs": 1}),
        _row("t2", "D0-cascade", intent={"continuations": 0, "protocol_repairs": 0}),
        _row("t3", "D0-cascade", intent=None),
    ]
    s = arm_stats(rows)
    assert s["total_continuations"] == pytest.approx(2.0)
    assert s["avg_continuations"] == pytest.approx(1.0)
    assert s["total_repairs"] == pytest.approx(1.0)
    assert s["avg_repairs"] == pytest.approx(0.5)


def test_arm_stats_missing_fields_default_to_zero():
    s = arm_stats([{"arm": "A", "task_id": "t"}])
    assert s["total_cost"] == 0.0 and s["count"] == 1 and s["failed"] == 0


def test_paired_stats_pairs_base_vs_other_arm_per_task():
    rows = [
        _row("t1", "A", cost_usd=1.0, wall_seconds=10.0),
        _row("t1", "D0-cascade", cost_usd=2.0, wall_seconds=20.0),
        _row("t2", "A", cost_usd=3.0, wall_seconds=30.0),
        _row("t2", "Vanilla", cost_usd=6.0, wall_seconds=60.0),
        _row("t3", "D0-cascade", cost_usd=9.0),  # no A row: unpaired
    ]
    pairs = paired_stats(rows, base_arm="A")
    by_task = {(p["task_id"], p["arm"]) for p in pairs}
    assert by_task == {("t1", "D0-cascade"), ("t2", "Vanilla")}
    p1 = next(p for p in pairs if p["task_id"] == "t1")
    assert p1["cost_delta"] == pytest.approx(1.0)
    assert p1["wall_delta"] == pytest.approx(10.0)


def test_paired_stats_wall_delta_none_when_missing():
    rows = [
        _row("t1", "A", wall_seconds=None),
        _row("t1", "D0-cascade", wall_seconds=5.0),
    ]
    p = paired_stats(rows)[0]
    assert p["wall_delta"] is None


def test_render_report_covers_sections_and_paired_deltas():
    rows = [
        _row("t1", "A", cost_usd=1.0, wall_seconds=10.0),
        _row("t1", "D0-cascade", cost_usd=2.0, wall_seconds=20.0,
             intent={"continuations": 2, "protocol_repairs": 1}),
    ]
    text = render_report(rows, base_arm="A")
    assert "per-arm totals" in text
    assert "paired A vs other arms" in text
    assert "paired aggregates" in text
    assert "per-model breakdown" in text
    assert "continuations total=2.0" in text
    assert "repairs total=1.0" in text
    assert "mean_delta_cost=$+1.000000" in text


def test_render_report_handles_failure_fallback_rows():
    rows = [{"task_id": "t1", "arm": "A", "failed": True, "worker_error": "boom",
             "api_calls": 0, "action_tool_calls": 0, "cost_usd": 0.0, "wall_seconds": 0.0}]
    text = render_report(rows, base_arm="A")
    assert "failed=1" in text


def test_main_prints_report_and_returns_zero(tmp_path, capsys):
    path = _write_ledger(tmp_path, [_row("t1", "A"), _row("t1", "D0-cascade")])
    rc = main(["--ledger", path])
    out = capsys.readouterr().out
    assert rc == 0
    assert "per-arm totals" in out


def test_main_missing_ledger_returns_two(tmp_path, capsys):
    rc = main(["--ledger", str(tmp_path / "missing.jsonl")])
    assert rc == 2
    assert "error" in capsys.readouterr().err


def test_report_payload_structure():
    rows = [
        _row("t1", "A", cost_usd=1.0, wall_seconds=10.0),
        _row("t1", "D0-cascade", cost_usd=2.0, wall_seconds=20.0,
             intent={"continuations": 2, "protocol_repairs": 1}),
    ]
    payload = report_payload(rows, base_arm="A")
    assert set(payload) == {"rows", "arms", "pairs", "paired_aggregates", "models"}
    assert payload["rows"] == 2
    assert payload["arms"]["D0-cascade"]["total_continuations"] == 2.0
    assert payload["paired_aggregates"]["D0-cascade"]["n"] == 1
    assert payload["paired_aggregates"]["D0-cascade"]["mean_delta_cost"] == pytest.approx(1.0)
    assert payload["models"][0]["model"] == "m-default"


def test_main_json_mode_emits_valid_json(tmp_path, capsys):
    path = _write_ledger(tmp_path, [_row("t1", "A"), _row("t1", "D0-cascade")])
    rc = main(["--ledger", path, "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["rows"] == 2 and "arms" in payload and "models" in payload


def _md_rows():
    return [
        _row("t1", "A", cost_usd=1.0, wall_seconds=10.0),
        _row("t1", "D0-cascade", cost_usd=2.0, wall_seconds=20.0,
             intent={"continuations": 2, "protocol_repairs": 1}),
        _row("t2", "A", cost_usd=3.0, wall_seconds=None),
        _row("t2", "D0-cascade", cost_usd=6.0, wall_seconds=40.0,
             intent={"continuations": 0, "protocol_repairs": 0}),
    ]


def test_render_markdown_has_gfm_tables_and_sections():
    text = render_markdown(_md_rows(), base_arm="A")
    assert "## Per-arm totals" in text
    assert "## Paired deltas (A vs other arms, per task)" in text
    assert "## Paired aggregates" in text
    assert "## Per-model breakdown" in text
    # GFM separator row present
    assert "| --- |" in text
    # header row present
    assert "| Arm | Rows | Failed | Cost |" in text
    # paired per-task delta rendered with sign
    assert "$+1.000000" in text
    assert "$+3.000000" in text
    # aggregates row for the non-base arm
    assert "| D0-cascade | 2 | $+2.000000 |" in text


def test_render_markdown_wall_delta_none_renders_na():
    rows = [
        _row("t1", "A", wall_seconds=None),
        _row("t1", "D0-cascade", wall_seconds=5.0),
    ]
    text = render_markdown(rows, base_arm="A")
    assert "n/a" in text


def test_render_markdown_escapes_pipes_in_cells():
    rows = [_row("ta|sk", "A"), _row("ta|sk", "D0-cascade", actor_model="mo|del")]
    text = render_markdown(rows, base_arm="A")
    assert "ta\\|sk" in text
    assert "mo\\|del" in text
    # no unescaped pipe inside a cell would break column count; escaped form present instead
    assert "| ta|sk |" not in text


def test_render_markdown_no_pairs_omits_paired_sections():
    rows = [_row("t1", "A"), _row("t2", "D0-cascade")]  # disjoint tasks: no pairs
    text = render_markdown(rows, base_arm="A")
    assert "## Per-arm totals" in text
    assert "Paired deltas" not in text
    assert "Paired aggregates" not in text


def test_main_markdown_flag_emits_markdown(tmp_path, capsys):
    path = _write_ledger(tmp_path, _md_rows())
    rc = main(["--ledger", path, "--markdown"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("# Dogfood report")
    assert "| Arm | Rows |" in out
    assert "## Paired aggregates" in out


def test_main_json_and_markdown_reject_each_other(tmp_path, capsys):
    path = _write_ledger(tmp_path, [_row("t1", "A")])
    rc = main(["--ledger", path, "--json", "--markdown"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "mutually exclusive" in captured.err


# -- verified task completion (verify dict rows) ---------------------------------

def _vrow(task, arm, passed, **over):
    row = _row(task, arm, verify={"exit_code": 0 if passed else 1, "passed": passed,
                                  "output_tail": "ok"}, **over)
    return row


def test_arm_stats_verify_counts_over_dict_rows_only():
    rows = [
        _vrow("t1", "D0-cascade", True),
        _vrow("t2", "D0-cascade", False),
        _vrow("t3", "D0-cascade", True),
        _row("t4", "D0-cascade", verify=None),
        _row("t5", "D0-cascade"),                      # verify absent
        _row("t6", "D0-cascade", verify="not-a-dict"),  # non-dict verify excluded
    ]
    s = arm_stats(rows)
    assert s["verify_passed"] == 2
    assert s["verify_total"] == 3
    assert s["verify_pass_rate"] == pytest.approx(0.6667, abs=1e-4)


def test_arm_stats_verify_all_fail_and_none():
    s = arm_stats([_vrow("t1", "A", False), _vrow("t2", "A", False)])
    assert s["verify_passed"] == 0 and s["verify_total"] == 2
    assert s["verify_pass_rate"] == pytest.approx(0.0)


def test_arm_stats_verify_without_dict_rows_rate_is_none():
    s = arm_stats([_row("t1", "A"), _row("t2", "A", verify=None)])
    assert s["verify_passed"] == 0 and s["verify_total"] == 0
    assert s["verify_pass_rate"] is None


def test_arm_stats_verify_missing_passed_key_counts_as_not_passed():
    rows = [_row("t1", "A", verify={"exit_code": 0}), _vrow("t2", "A", True)]
    s = arm_stats(rows)
    assert s["verify_passed"] == 1 and s["verify_total"] == 2
    assert s["verify_pass_rate"] == pytest.approx(0.5)


def test_verify_tracking_distinguishes_arms_a_vs_d0_cascade():
    rows = [
        _vrow("t1", "A", True),
        _vrow("t2", "A", False),
        _vrow("t1", "D0-cascade", True),
        _vrow("t2", "D0-cascade", True),
    ]
    grouped = rows_by_arm(rows)
    a = arm_stats(grouped["A"])
    d = arm_stats(grouped["D0-cascade"])
    assert (a["verify_passed"], a["verify_total"]) == (1, 2)
    assert a["verify_pass_rate"] == pytest.approx(0.5)
    assert (d["verify_passed"], d["verify_total"]) == (2, 2)
    assert d["verify_pass_rate"] == pytest.approx(1.0)


def test_render_report_prints_per_arm_verify_fields():
    rows = [_vrow("t1", "A", True), _vrow("t2", "A", False),
            _vrow("t1", "D0-cascade", True)]
    text = render_report(rows, base_arm="A")
    assert "verify_passed=1 verify_total=2" in text
    assert "verify_pass_rate=0.5000" in text
    assert "verify_passed=1 verify_total=1" in text
    assert "verify_pass_rate=1.0000" in text


def test_render_report_verify_none_renders_n_a():
    text = render_report([_row("t1", "A")], base_arm="A")
    assert "verify_passed=0 verify_total=0 verify_pass_rate=n/a" in text


def test_render_markdown_per_arm_table_reports_verify_columns():
    rows = [_vrow("t1", "A", True), _vrow("t2", "A", False),
            _vrow("t1", "D0-cascade", True)]
    text = render_markdown(rows, base_arm="A")
    assert "| Verify passed | Verify total | Verify pass rate |" in text
    assert "| Arm | Rows | Failed | Cost |" in text  # existing columns intact
    assert "| A | 2 | 0 | $2.000000" in text
    assert "| 1 | 2 | 0.5000 |" in text
    assert "| D0-cascade | 1 | 0 | $1.000000" in text
    assert "| 1 | 1 | 1.0000 |" in text


def test_render_markdown_verify_na_when_no_dict_rows():
    text = render_markdown([_row("t1", "A")], base_arm="A")
    assert "| 0 | 0 | n/a |" in text


def test_report_payload_arms_carry_verify_fields_top_level_unchanged():
    rows = [_vrow("t1", "A", True), _vrow("t2", "A", False),
            _vrow("t1", "D0-cascade", True)]
    payload = report_payload(rows, base_arm="A")
    assert set(payload) == {"rows", "arms", "pairs", "paired_aggregates", "models"}
    assert payload["arms"]["A"]["verify_passed"] == 1
    assert payload["arms"]["A"]["verify_total"] == 2
    assert payload["arms"]["A"]["verify_pass_rate"] == pytest.approx(0.5)
    assert payload["arms"]["D0-cascade"]["verify_passed"] == 1
    assert payload["arms"]["D0-cascade"]["verify_total"] == 1
    assert payload["arms"]["D0-cascade"]["verify_pass_rate"] == pytest.approx(1.0)


def test_main_text_output_includes_verify_lines(tmp_path, capsys):
    path = _write_ledger(tmp_path, [_vrow("t1", "A", True), _vrow("t1", "D0-cascade", False)])
    rc = main(["--ledger", path])
    out = capsys.readouterr().out
    assert rc == 0
    assert "verify_passed=1 verify_total=1 verify_pass_rate=1.0000" in out
    assert "verify_passed=0 verify_total=1 verify_pass_rate=0.0000" in out
