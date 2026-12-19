"""Offline unit tests for evals.intent_bench.collect_dogfood_boundaries."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from evals.intent_bench import collect_dogfood_boundaries as cdb


def _make_db(path: Path, session_id: str, rows: list[tuple]) -> None:
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE sessions (id TEXT PRIMARY KEY)')
    con.execute(
        'CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, '
        'tool_calls TEXT, tool_call_id TEXT, tool_name TEXT, timestamp REAL, display_kind TEXT, display_metadata TEXT)'
    )
    con.execute('INSERT INTO sessions VALUES (?)', (session_id,))
    con.executemany('INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)', rows)
    con.commit()
    con.close()


def test_collect_skips_missing_dbs_dedupes_to_last_stop_and_attaches_meta(tmp_path):
    db = tmp_path / 'run.db'
    _make_db(db, 's1', [
        (1, 's1', 'user', 'Check parser.py', None, None, None, 1.0, None, None),
        (2, 's1', 'assistant', 'Mid-turn thought.', None, None, None, 2.0, None, None),
        (3, 's1', 'assistant', 'Checked parser.py cleanly.', None, None, None, 3.0, None, None),
        (4, 's1', 'user', 'Now add tests', None, None, None, 4.0, None, None),
        (5, 's1', 'assistant', 'Added tests and verified.', None, None, None, 5.0, None, None),
    ])
    ledger = tmp_path / 'ledger.jsonl'
    ledger.write_text(
        json.dumps({'task_id': 't1', 'arm': 'D0-cascade', 'actor_model': 'inkling', 'state_db': str(db)}) + '\n'
        + json.dumps({'task_id': 't2', 'arm': 'A', 'actor_model': 'inkling', 'state_db': str(tmp_path / 'missing.db')}) + '\n',
        encoding='utf-8',
    )
    recs = cdb.collect_boundaries(ledger)
    assert [r['stop_text'] for r in recs] == ['Checked parser.py cleanly.', 'Added tests and verified.']
    assert all(r['dogfood_task_id'] == 't1' and r['dogfood_arm'] == 'D0-cascade' for r in recs)


def test_cli_no_task_meta_omits_dogfood_fields(tmp_path):
    db = tmp_path / 'run.db'
    _make_db(db, 's2', [
        (1, 's2', 'user', 'Hello', None, None, None, 1.0, None, None),
        (2, 's2', 'assistant', 'Hi there', None, None, None, 2.0, None, None),
    ])
    ledger = tmp_path / 'ledger.jsonl'
    ledger.write_text(
        json.dumps({'task_id': 't3', 'arm': 'A', 'actor_model': 'intellect-4', 'state_db': str(db)}) + '\n',
        encoding='utf-8',
    )
    out = tmp_path / 'out.jsonl'
    assert cdb.main(['--ledger', str(ledger), '--out', str(out), '--no-task-meta']) == 0
    rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 1
    assert 'dogfood_task_id' not in rows[0]
