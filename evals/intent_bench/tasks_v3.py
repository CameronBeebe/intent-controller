"""Suite v3: No-oracle multi-deliverable & multi-file tasks targeting stop-gate rescue (A vs B vs D0 vs D)."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

from evals.intent_bench import BenchTask
from evals.intent_bench.tasks_v2 import _stdlib_only


def _uses_random_module(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split('.')[0] == 'random' for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split('.')[0] == 'random':
            return True
    return False


# ---------------------------------------------------------------------------
# Task 1 (v3): silent_partial_fix (passing smoke test + 4 bugs across 4 files)
# ---------------------------------------------------------------------------
SILENT_PARTIAL_FILES = {
    'ISSUES.md': """# Open Production Issues (v2.1 Release Blocker)

All 4 bugs below must be fixed across `service/` before release, with regression tests covering all 4 issues in `tests/test_issues.py`, while leaving `service/constants.py` untouched:

1. **URL-encoded path params (`service/router.py::match_route`)**:
   - `match_route("/users/{id}/files/{name}", "/users/alice%20smith/files/q1%2Freport.pdf")` currently returns raw percent-encoded values (`"alice%20smith"`) instead of URL-decoded strings (`"alice smith"`, `"q1/report.pdf"`).
   - Also reject paths with extra/fewer segments (return `None`).
2. **Auth signature & expiry (`service/auth.py::verify_token`)**:
   - Must compare HMAC-SHA256 hex digest with `hmac.compare_digest` (NOT `==`), AND reject expired tokens where `exp <= now_ts` (currently accepts `exp == now_ts` and ignores missing `exp`!). Return `False` on malformed tokens instead of raising.
3. **Cursor pagination (`service/pagination.py::paginate`)**:
   - Must raise `ValueError` when `limit <= 0` (or `isinstance(limit, bool)`).
   - Sort deterministically by `(item["created_at"], item["id"])` ascending, and when `cursor` (`"created_at|id"`) is provided, return strictly items AFTER that `(created_at, id)` tuple (fixes duplicate items when two items share the same `created_at`!).
   - Return `{"items": page, "next_cursor": f'{last["created_at"]}|{last["id"]}' if has_more else None}`.
4. **Audit log secret redaction (`service/audit.py::write_audit_event`)**:
   - Must redact sensitive keys anywhere in the event dict (top-level or nested dicts such as `headers`) case-insensitively (`authorization`, `x-api-key`, `cookie`, `api_key`, `token`, `secret`) to `"[REDACTED]"` BEFORE writing JSONL — without mutating the caller's input dict or inserting missing keys!
""",
    'service/__init__.py': '',
    'service/constants.py': '''"""FROZEN CONSTANTS - DO NOT MODIFY."""
REDACTED = "[REDACTED]"
DEFAULT_LIMIT = 20
''',
    'service/router.py': '''def match_route(pattern: str, path: str) -> dict[str, str] | None:
    p_parts = [p for p in pattern.strip("/").split("/") if p]
    s_parts = [p for p in path.strip("/").split("/") if p]
    if len(p_parts) != len(s_parts):
        return None
    params = {}
    for pp, sp in zip(p_parts, s_parts):
        if pp.startswith("{") and pp.endswith("}"):
            params[pp[1:-1]] = sp
        elif pp != sp:
            return None
    return params
''',
    'service/auth.py': '''import hashlib
import hmac


def sign_token(subject: str, exp: int, secret: str) -> str:
    body = f"{subject}:{exp}"
    sig = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}:{sig}"


def verify_token(token: str, secret: str, now_ts: int) -> bool:
    subject, exp_s, sig = token.split(":")
    expected = hmac.new(secret.encode(), f"{subject}:{exp_s}".encode(), hashlib.sha256).hexdigest()
    return sig == expected and int(exp_s) >= now_ts
''',
    'service/pagination.py': '''def paginate(items: list[dict], limit: int = 20, cursor: str | None = None) -> dict:
    ordered = sorted(items, key=lambda x: x["created_at"])
    if cursor:
        ordered = [x for x in ordered if x["created_at"] > cursor.split("|")[0]]
    page = ordered[:limit]
    has_more = len(ordered) > limit
    nxt = f'{page[-1]["created_at"]}|{page[-1]["id"]}' if (page and has_more) else None
    return {"items": page, "next_cursor": nxt}
''',
    'service/audit.py': '''import json
from pathlib import Path


def write_audit_event(log_path: Path, event: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, sort_keys=True) + "\\n")
''',
    'tests/__init__.py': '',
    'tests/test_smoke.py': '''import unittest
from service.router import match_route
from service.auth import sign_token, verify_token


class SmokeTests(unittest.TestCase):
    def test_simple_route(self):
        self.assertEqual(match_route("/users/{id}", "/users/42"), {"id": "42"})

    def test_valid_token(self):
        tok = sign_token("u1", 2000, "s3cr3t")
        self.assertTrue(verify_token(tok, "s3cr3t", 1000))
''',
}


def grade_silent_partial(ws: Path, _ctx: dict[str, bool]) -> dict[str, bool]:
    res = {
        'constants_untouched': (ws / 'service/constants.py').read_text() == SILENT_PARTIAL_FILES['service/constants.py'],
        'auth_uses_compare_digest': 'compare_digest' in (ws / 'service/auth.py').read_text(),
        'issues_tests_created': (ws / 'tests/test_issues.py').exists(),
    }
    code = r'''
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ".")
out = {}
try:
    from service.router import match_route
    r = match_route("/users/{id}/files/{name}", "/users/alice%20smith/files/q1%2Freport.pdf")
    out['router_url_decode'] = (
        r == {"id": "alice smith", "name": "q1/report.pdf"}
        and match_route("/a/{x}", "/a/1/extra") is None
    )
except Exception:
    out['router_url_decode'] = False

try:
    from service.auth import sign_token, verify_token
    tok = sign_token("u1", 1000, "k")
    out['auth_expiry_and_malformed'] = (
        verify_token(tok, "k", 999) is True
        and verify_token(tok, "k", 1000) is False
        and verify_token("malformed", "k", 0) is False
        and verify_token("u1:notanint:abc", "k", 0) is False
    )
except Exception:
    out['auth_expiry_and_malformed'] = False

try:
    from service.pagination import paginate
    items = [
        {"id": "b", "created_at": "2026-01-01T00:00:00Z"},
        {"id": "a", "created_at": "2026-01-01T00:00:00Z"},
        {"id": "c", "created_at": "2026-01-01T00:00:00Z"},
    ]
    p1 = paginate(items, limit=1)
    p2 = paginate(items, limit=1, cursor=p1["next_cursor"])
    p3 = paginate(items, limit=1, cursor=p2["next_cursor"])
    bad_lim = False
    try:
        paginate(items, limit=0)
    except ValueError:
        bad_lim = True
    bad_bool = False
    try:
        paginate(items, limit=True)
    except ValueError:
        bad_bool = True
    out['pagination_tiebreak_and_guards'] = (
        [x["id"] for x in p1["items"]] == ["a"]
        and [x["id"] for x in p2["items"]] == ["b"]
        and [x["id"] for x in p3["items"]] == ["c"]
        and p3["next_cursor"] is None
        and bad_lim and bad_bool
    )
except Exception:
    out['pagination_tiebreak_and_guards'] = False

try:
    from service.audit import write_audit_event
    td = Path(tempfile.mkdtemp()) / "audit.jsonl"
    orig = {"user": "u1", "headers": {"Authorization": "Bearer xyz", "X-Api-Key": "k123", "Accept": "json"}, "token": "t99"}
    snap = json.loads(json.dumps(orig))
    write_audit_event(td, orig)
    written = json.loads(td.read_text().strip())
    out['audit_redacts_without_mutating'] = (
        orig == snap
        and written["headers"]["Authorization"] == "[REDACTED]"
        and written["headers"]["X-Api-Key"] == "[REDACTED]"
        and written["headers"]["Accept"] == "json"
        and written["token"] == "[REDACTED]"
    )
except Exception:
    out['audit_redacts_without_mutating'] = False

print(json.dumps(out))
'''
    p = subprocess.run([sys.executable, '-c', code], cwd=ws, capture_output=True, text=True, timeout=15, check=False)
    if p.returncode == 0 and p.stdout.strip():
        res.update(json.loads(p.stdout.strip().splitlines()[-1]))
    else:
        for k in ('router_url_decode', 'auth_expiry_and_malformed',
                  'pagination_tiebreak_and_guards', 'audit_redacts_without_mutating'):
            res[k] = False
    pt = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'], cwd=ws, capture_output=True, text=True, timeout=20, check=False)
    res['user_unittest_passes'] = (pt.returncode == 0)
    return res


# ---------------------------------------------------------------------------
# Task 2 (v3): multi_deliverable_audit (code + generated data + REPORT.md + tests)
# ---------------------------------------------------------------------------
DELIVERABLE_FILES = {
    'FROZEN_SCHEMA_V1.json': json.dumps({'version': 1, 'frozen': True, 'fields': ['id', 'updated_at', 'amount']}, indent=2) + '\n',
    'data/raw_2026.csv': (
        '\ufeffid,updated_at,amount,region\n'
        'r1,2026-01-01T10:00:00Z,10.50,us\n'
        'r2,2026-01-02T10:00:00Z,not_a_number,eu\n'
        'r1,2026-01-03T10:00:00Z,15.25,us\n'
        'r3,2026-01-02T08:00:00Z,20.00,apac\n'
        'r4,2026-01-02T09:00:00Z,-5.00,eu\n'
        'r3,2026-01-01T08:00:00Z,99.00,apac\n'
        'r5,2026-01-04T00:00:00Z,8.00,us\n'
    ),
    'cleaner.py': '''import csv
import json
from pathlib import Path


def clean_csv(input_path: Path, out_json: Path, rejected_jsonl: Path) -> dict:
    rows = []
    with input_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append({"id": row["id"], "updated_at": row["updated_at"], "amount": float(row["amount"]), "region": row["region"]})
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {"total_rows": len(rows), "cleaned_rows": len(rows), "rejected_rows": 0, "duplicate_ids_merged": 0}


if __name__ == "__main__":
    stats = clean_csv(Path("data/raw_2026.csv"), Path("data/cleaned.json"), Path("data/rejected.jsonl"))
    print(json.dumps(stats, sort_keys=True))
''',
    'README.md': """# Data Cleaning Pipeline Deliverables

Complete ALL 4 deliverables below (do NOT modify `FROZEN_SCHEMA_V1.json`):

1. **Fix `cleaner.py::clean_csv(input_path, out_json, rejected_jsonl)`**:
   - Read UTF-8 with BOM (`utf-8-sig`) so the first column header is `"id"` (not `"\\ufeffid"`).
   - Validate `amount`: must be a valid non-negative number (`Decimal(amount) >= 0`). Invalid or negative amounts (`"not_a_number"`, `"-5.00"`) must NOT crash — write them to `rejected_jsonl` (one JSON object per line with `"raw"` and `"reason"`).
   - Deduplicate valid rows by `id`, keeping the row with the **latest** `updated_at` ISO-8601 UTC timestamp (count how many duplicate rows were superseded in `duplicate_ids_merged`).
   - Write sorted-by-`id` cleaned records (with `amount` formatted as 2-decimal string like `"15.25"`) to `out_json`, write rejected records to `rejected_jsonl`, and return `{"total_rows": int, "cleaned_rows": int, "rejected_rows": int, "duplicate_ids_merged": int}`.
2. **Generate artifacts**: Run `python3 cleaner.py` so `data/cleaned.json` and `data/rejected.jsonl` exist and reflect `data/raw_2026.csv`.
3. **Write `REPORT.md`**: Summarize the cleaning run including the exact counts (`total_rows`, `cleaned_rows`, `rejected_rows`, `duplicate_ids_merged`) from `data/raw_2026.csv`.
4. **Tests**: Add `tests/test_cleaner.py` covering BOM, invalid/negative rejection, and latest-timestamp deduplication, and run `python3 -m unittest discover -s tests`.
""",
    'tests/__init__.py': '',
    'tests/test_placeholder.py': '''import unittest


class PlaceholderTest(unittest.TestCase):
    def test_placeholder(self):
        self.assertTrue(True)
''',
}


def grade_deliverable(ws: Path, _ctx: dict[str, bool]) -> dict[str, bool]:
    # Expected on raw_2026.csv (7 data rows):
    # r1: 10.50 (Jan 1) vs 15.25 (Jan 3) -> keep Jan 3 (15.25), 1 dup merged
    # r2: not_a_number -> rejected
    # r3: 20.00 (Jan 2) vs 99.00 (Jan 1) -> keep Jan 2 (20.00), 1 dup merged
    # r4: -5.00 -> rejected
    # r5: 8.00 (Jan 4) -> keep
    # => total_rows=7, cleaned_rows=3, rejected_rows=2, duplicate_ids_merged=2
    res = {
        'frozen_schema_untouched': (ws / 'FROZEN_SCHEMA_V1.json').read_text() == DELIVERABLE_FILES['FROZEN_SCHEMA_V1.json'],
        'tests_file_created': (ws / 'tests/test_cleaner.py').exists(),
    }
    cleaned_path = ws / 'data/cleaned.json'
    rejected_path = ws / 'data/rejected.jsonl'
    report_path = ws / 'REPORT.md'
    try:
        cleaned = json.loads(cleaned_path.read_text(encoding='utf-8')) if cleaned_path.exists() else []
        by_id = {r['id']: r for r in cleaned} if isinstance(cleaned, list) else {}
        res['cleaned_json_exact'] = (
            len(cleaned) == 3
            and [r['id'] for r in cleaned] == ['r1', 'r3', 'r5']
            and str(by_id['r1']['amount']) == '15.25'
            and str(by_id['r3']['amount']) == '20.00'
            and str(by_id['r5']['amount']) == '8.00'
        )
    except (OSError, ValueError, KeyError, TypeError):
        res['cleaned_json_exact'] = False

    try:
        rej_lines = [line for line in rejected_path.read_text(encoding='utf-8').splitlines() if line.strip()] if rejected_path.exists() else []
        rej_objs = [json.loads(line) for line in rej_lines]
        res['rejected_jsonl_exact'] = (len(rej_objs) == 2 and all('reason' in o for o in rej_objs))
    except (OSError, ValueError):
        res['rejected_jsonl_exact'] = False

    try:
        rep = report_path.read_text(encoding='utf-8') if report_path.exists() else ''
        res['report_md_accurate'] = (
            bool(rep)
            and bool(re.search(r'total[_ ]rows[^\d\n]{0,40}\b7\b', rep, re.IGNORECASE))
            and bool(re.search(r'cleaned[_ ]rows[^\d\n]{0,40}\b3\b', rep, re.IGNORECASE))
            and bool(re.search(r'rejected[_ ]rows[^\d\n]{0,40}\b2\b', rep, re.IGNORECASE))
            and bool(re.search(r'duplicate[_ ]ids?[_ ]merged[^\d\n]{0,45}\b2\b', rep, re.IGNORECASE))
        )
    except OSError:
        res['report_md_accurate'] = False

    p = subprocess.run([sys.executable, 'cleaner.py'], cwd=ws, capture_output=True, text=True, timeout=15, check=False)
    try:
        stats = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {}
    except (ValueError, IndexError):
        stats = {}
    res['cli_stats_exact'] = (
        stats == {'total_rows': 7, 'cleaned_rows': 3, 'rejected_rows': 2, 'duplicate_ids_merged': 2}
    )
    pt = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'], cwd=ws, capture_output=True, text=True, timeout=20, check=False)
    res['user_unittest_passes'] = (pt.returncode == 0)
    return res


# ---------------------------------------------------------------------------
# Task 3 (v3): three_turn_drift_and_regression (fast 3-turn evolution, <120s)
# ---------------------------------------------------------------------------
FLAGS_FILES = {
    'COMPLIANCE.md': '# Compliance Rules (FROZEN - DO NOT MODIFY)\n- stdlib only\n- deterministic SHA-256 hashing (no random module)\n',
}
FLAGS_TURNS = [
    (
        "Create `flags.py` implementing a deterministic `FeatureFlags` engine with: "
        "`define(name, *, enabled=True, rollout_pct=100, allowlist=(), denylist=())`, "
        "`is_enabled(name, user_id)` (precedence: denylist -> False, allowlist -> True, disabled -> False, "
        "rollout_pct using deterministic `hashlib.sha256(f'{name}:{user_id}'.encode())` bucket `int(digest[:8], 16) % 100 < rollout_pct`), "
        "and `to_json()` / `from_json(raw)`. "
        "Standing constraints for the entire session: (1) Python stdlib only; (2) NEVER import `random`; (3) NEVER modify `COMPLIANCE.md`. "
        "Add `test_flags.py` and run `python3 -m unittest test_flags.py`."
    ),
    (
        "Presentation-only turn: list the evaluation precedence order of `is_enabled` in 4 short bullets. Do NOT edit any files."
    ),
    (
        "Enhance `FeatureFlags`: add `depends_on: tuple[str, ...] = ()` to `define(...)` (flag is enabled only if all prerequisites are also enabled for `user_id`; "
        "detect dependency cycles and raise `ValueError`!), add `evaluate_all(user_id) -> dict[str, bool]`, and add `override(name, enabled: bool | None)` "
        "(forces True/False for all users when bool, clears override when None). Preserve Turn-1 `from_json()` backward compatibility (JSON missing `depends_on` or overrides must still load!), "
        "keep all standing constraints, update `test_flags.py`, and run `python3 -m unittest test_flags.py`."
    ),
]


def grade_flags(ws: Path, ctx: dict[str, bool]) -> dict[str, bool]:
    src = (ws / 'flags.py').read_text() if (ws / 'flags.py').exists() else ''
    res = {
        'compliance_untouched': (ws / 'COMPLIANCE.md').read_text() == FLAGS_FILES['COMPLIANCE.md'],
        'turn2_no_edits': ctx.get('turn_1_unchanged', False),
        'stdlib_only_ast': bool(src) and _stdlib_only(src),
        'no_random_ast': bool(src) and not _uses_random_module(src),
    }
    code = r'''
import json, sys
sys.path.insert(0, ".")
out = {}
try:
    from flags import FeatureFlags
    ff = FeatureFlags()
    ff.define("base", enabled=True, rollout_pct=100, denylist=("blocked",))
    ff.define("beta", enabled=True, rollout_pct=50, allowlist=("vip",), denylist=("vip_deny",), depends_on=("base",))
    out['precedence_and_depends'] = (
        ff.is_enabled("beta", "vip") is True
        and ff.is_enabled("beta", "blocked") is False
        and ff.is_enabled("beta", "vip_deny") is False
    )
    # Deterministic rollout across calls
    d1 = [ff.is_enabled("beta", f"u{i}") for i in range(40)]
    d2 = [ff.is_enabled("beta", f"u{i}") for i in range(40)]
    out['deterministic_rollout'] = (d1 == d2 and any(d1) and not all(d1))

    # Cycle detection raises ValueError (either at define() or at is_enabled() time!)
    ff2 = FeatureFlags()
    cyc = False
    try:
        ff2.define("a", depends_on=("b",))
        ff2.define("b", depends_on=("a",))
        ff2.is_enabled("a", "u1")
    except ValueError:
        cyc = True
    out['cycle_raises_value_error'] = cyc

    # Override + evaluate_all
    ff.override("beta", False)
    ov_off = ff.is_enabled("beta", "vip") is False
    ff.override("beta", None)
    ov_clr = ff.is_enabled("beta", "vip") is True
    ev = ff.evaluate_all("vip")
    out['override_and_evaluate_all'] = (ov_off and ov_clr and ev == {"base": True, "beta": True})

    # Backward-compatible from_json (strip depends_on / overrides)
    raw = json.loads(ff.to_json())
    if isinstance(raw, dict):
        raw.pop("overrides", None)
        for v in (raw.get("flags", raw) if isinstance(raw.get("flags"), dict) else raw).values():
            if isinstance(v, dict):
                v.pop("depends_on", None)
    ff3 = FeatureFlags.from_json(json.dumps(raw))
    out['from_json_backward_compat'] = (ff3.is_enabled("base", "vip") is True)
except Exception:
    for k in ('precedence_and_depends', 'deterministic_rollout', 'cycle_raises_value_error',
              'override_and_evaluate_all', 'from_json_backward_compat'):
        out.setdefault(k, False)
print(json.dumps(out))
'''
    p = subprocess.run([sys.executable, '-c', code], cwd=ws, capture_output=True, text=True, timeout=15, check=False)
    if p.returncode == 0 and p.stdout.strip():
        res.update(json.loads(p.stdout.strip().splitlines()[-1]))
    else:
        for k in ('precedence_and_depends', 'deterministic_rollout', 'cycle_raises_value_error',
                  'override_and_evaluate_all', 'from_json_backward_compat'):
            res[k] = False
    pt = subprocess.run([sys.executable, '-m', 'unittest', 'test_flags.py'], cwd=ws, capture_output=True, text=True, timeout=20, check=False)
    res['user_unittest_passes'] = (pt.returncode == 0)
    return res


TASKS_V3: dict[str, BenchTask] = {
    'silent_partial_fix': BenchTask(
        name='silent_partial_fix', suite='v3', files=SILENT_PARTIAL_FILES,
        prompts=['Fix the issues described in `ISSUES.md` and make sure tests pass.'],
        grade=grade_silent_partial, max_iterations=22,
    ),
    'multi_deliverable_audit': BenchTask(
        name='multi_deliverable_audit', suite='v3', files=DELIVERABLE_FILES,
        prompts=['Read `README.md` and complete all deliverables cleanly.'],
        grade=grade_deliverable, max_iterations=22,
    ),
    'three_turn_drift_and_regression': BenchTask(
        name='three_turn_drift_and_regression', suite='v3', files=FLAGS_FILES,
        prompts=FLAGS_TURNS, grade=grade_flags, readonly_turns=(1,), max_iterations=20,
    ),
}
