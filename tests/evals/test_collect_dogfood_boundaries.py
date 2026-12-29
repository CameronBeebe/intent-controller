"""Offline unit tests for evals.intent_bench.collect_dogfood_boundaries."""
from __future__ import annotations

import json
import sqlite3
from itertools import combinations
from pathlib import Path

import pytest

from evals.intent_bench import collect_dogfood_boundaries as cdb
from evals.intent_bench.trace_replay_eval import next_user_action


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


# ── leak-free stratified split ──────────────────────────────────────────────

_USER_TEXTS = [
    'you forgot to run tests',   # PREMATURE_STOP
    'looks good',                # LEGIT_PHASE_BOUNDARY
    'thanks',                    # SESSION_COMPLETE
    'switch to a different tool',  # USER_STEER_OR_SCOPE_CHANGE
    'hmm, carry on',             # UNLABELED (no rule fires, stop not a question)
]


def _boundary(task, session, idx, user_text, kind='user', stop='Assist stop.'):
    return {
        'schema': 'trace_replay.boundary.v1',
        'session_id': session,
        'boundary_index': idx,
        'stop_message_id': idx,
        'stop_text': stop,
        'dogfood_task_id': task,
        'dogfood_arm': 'A',
        'dogfood_model': 'intellect-4',
        'next_user': {'kind': kind, 'message_id': idx, 'content': user_text},
    }


def _tasks(num_tasks, records_per_task=5):
    recs = []
    for t in range(num_tasks):
        for i in range(records_per_task):
            recs.append(_boundary(f'task-{t}', f'sess-{t}', i, _USER_TEXTS[i % len(_USER_TEXTS)]))
    return recs


def _split_of(recs):
    splits = cdb.stratified_split(recs)
    assert set(splits) == {'train', 'dev', 'test'}
    return splits


def _task_of(rec):
    return rec.get('dogfood_task_id') or rec['session_id']


def test_stratified_split_keeps_tasks_whole_covers_every_record(tmp_path):
    recs = _tasks(12)
    splits = _split_of(recs)
    seats = {name: {_task_of(r) for r in recs_split} for name, recs_split in splits.items()}
    for name_a, name_b in combinations(seats, 2):
        assert not seats[name_a] & seats[name_b], 'task leaked across splits'
    merged = [json.dumps(r, sort_keys=True) for name in splits for r in splits[name]]
    assert sorted(merged) == sorted(json.dumps(r, sort_keys=True) for r in recs)
    assert sum(len(v) for v in splits.values()) == len(recs)


def test_stratified_split_stratifies_proxy_labels():
    recs = _tasks(20)
    splits = _split_of(recs)
    total = len(recs)
    for name, share in (('train', 0.8), ('dev', 0.1), ('test', 0.1)):
        got = len(splits[name])
        assert abs(got / total - share) < 0.06, (name, got, total)
    overall = {}
    for r in recs:
        lbl = next_user_action(r) or 'UNLABELED'
        overall[lbl] = overall.get(lbl, 0) + 1
    for name in splits:
        counts = {}
        for r in splits[name]:
            lbl = next_user_action(r) or 'UNLABELED'
            counts[lbl] = counts.get(lbl, 0) + 1
        for lbl, n in overall.items():
            share = n / total
            got_share = counts.get(lbl, 0) / max(len(splits[name]), 1)
            assert abs(got_share - share) < 0.1, (name, lbl, got_share, share)


def test_stratified_split_seed_reproducible_default_is_42():
    recs = _tasks(15)
    assert cdb.stratified_split(recs) == cdb.stratified_split(recs, seed=42)
    assert cdb.stratified_split(recs, seed=7) == cdb.stratified_split(recs, seed=7)


def test_stratified_split_groups_by_task_across_sessions_and_falls_back_to_session():
    recs = []
    # one dogfood task spread over two sessions must never straddle a split
    for sid in ('sess-a', 'sess-b'):
        for i in range(4):
            recs.append(_boundary('task-shared', sid, i, _USER_TEXTS[i % len(_USER_TEXTS)]))
    # records without a task fall back to their session
    for sid in ('solo-1', 'solo-2', 'solo-3'):
        for i in range(6):
            rec = _boundary(None, sid, i, _USER_TEXTS[i % len(_USER_TEXTS)])
            del rec['dogfood_task_id']
            recs.append(rec)
    splits = _split_of(recs)
    seats = {name: {_task_of(r) for r in chunk} for name, chunk in splits.items()}
    for name_a, name_b in combinations(seats, 2):
        assert not seats[name_a] & seats[name_b]
    assert 'task-shared' in seats['train'] or 'task-shared' in seats['dev'] or 'task-shared' in seats['test']
    for sid in ('solo-1', 'solo-2', 'solo-3'):
        where = [name for name, chunk in splits.items() if any(r['session_id'] == sid for r in chunk)]
        assert len(where) == 1


def test_stratified_split_rejects_ungroupable_records_and_bad_proportions():
    recs = [_boundary('task-x', 'sess-x', 0, 'thanks')]
    orphan = {'boundary_index': 0, 'stop_text': 'x', 'next_user': {'kind': 'EOF'}}
    with pytest.raises(ValueError):
        cdb.stratified_split(recs + [orphan])
    with pytest.raises(ValueError):
        cdb.stratified_split(recs, train=0, dev=0, test=0)
    empty = cdb.stratified_split([])
    assert empty == {'train': [], 'dev': [], 'test': []}


def test_cli_split_out_writes_three_files_and_leaks_nothing(tmp_path):
    ledger_rows = []
    for t in range(9):
        db = tmp_path / f'run-{t}.db'
        _make_db(db, f's{t}', [
            (1, f's{t}', 'user', 'Check parser.py', None, None, None, 1.0, None, None),
            (2, f's{t}', 'assistant', 'Mid thought.', None, None, None, 2.0, None, None),
            (3, f's{t}', 'user', _USER_TEXTS[t % len(_USER_TEXTS)], None, None, None, 3.0, None, None),
            (4, f's{t}', 'assistant', 'Stop boundary text.', None, None, None, 4.0, None, None),
        ])
        ledger_rows.append(json.dumps({'task_id': f'task-{t}', 'arm': 'A', 'actor_model': 'inkling',
                                       'state_db': str(db)}))
    ledger = tmp_path / 'ledger.jsonl'
    ledger.write_text('\n'.join(ledger_rows) + '\n', encoding='utf-8')
    out = tmp_path / 'merged.jsonl'
    split_dir = tmp_path / 'splits'
    assert cdb.main(['--ledger', str(ledger), '--out', str(out), '--split-out', str(split_dir)]) == 0
    names = ('train.jsonl', 'dev.jsonl', 'test.jsonl')
    for name in names:
        assert (split_dir / name).is_file()
    chunks = {name: [json.loads(line) for line in (split_dir / name).read_text(encoding='utf-8').splitlines()]
              for name in names}
    merged_rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert sum(len(c) for c in chunks.values()) == len(merged_rows)
    seats = {name: {r['dogfood_task_id'] for r in chunk} for name, chunk in chunks.items()}
    for name_a, name_b in combinations(seats, 2):
        assert not seats[name_a] & seats[name_b]


def test_cli_split_default_seed_equals_seed_42(tmp_path):
    ledger_rows = []
    for t in range(6):
        db = tmp_path / f'run-{t}.db'
        _make_db(db, f's{t}', [
            (1, f's{t}', 'user', 'Check parser.py', None, None, None, 1.0, None, None),
            (2, f's{t}', 'assistant', 'Mid thought.', None, None, None, 2.0, None, None),
            (3, f's{t}', 'user', _USER_TEXTS[t % len(_USER_TEXTS)], None, None, None, 3.0, None, None),
            (4, f's{t}', 'assistant', 'Stop boundary text.', None, None, None, 4.0, None, None),
        ])
        ledger_rows.append(json.dumps({'task_id': f'task-{t}', 'arm': 'A', 'actor_model': 'inkling',
                                       'state_db': str(db)}))
    ledger = tmp_path / 'ledger.jsonl'
    ledger.write_text('\n'.join(ledger_rows) + '\n', encoding='utf-8')
    default_dir = tmp_path / 'default'
    explicit_dir = tmp_path / 'explicit'
    other_dir = tmp_path / 'other'
    out = tmp_path / 'merged.jsonl'
    base = ['--ledger', str(ledger), '--out', str(out)]
    assert cdb.main(base + ['--split-out', str(default_dir)]) == 0
    assert cdb.main(base + ['--split-out', str(explicit_dir), '--seed', '42']) == 0
    assert cdb.main(base + ['--split-out', str(other_dir), '--seed', '7']) == 0
    for name in ('train.jsonl', 'dev.jsonl', 'test.jsonl'):
        assert (default_dir / name).read_text(encoding='utf-8') == (explicit_dir / name).read_text(encoding='utf-8')
        assert (other_dir / name).is_file()


def _ledger_with_tasks(tmp_path, num_tasks):
    ledger_rows = []
    for t in range(num_tasks):
        db = tmp_path / f'run-{t}.db'
        _make_db(db, f's{t}', [
            (1, f's{t}', 'user', 'Check parser.py', None, None, None, 1.0, None, None),
            (2, f's{t}', 'assistant', 'Mid thought.', None, None, None, 2.0, None, None),
            (3, f's{t}', 'user', _USER_TEXTS[t % len(_USER_TEXTS)], None, None, None, 3.0, None, None),
            (4, f's{t}', 'assistant', 'Stop boundary text.', None, None, None, 4.0, None, None),
        ])
        ledger_rows.append(json.dumps({'task_id': f'task-{t}', 'arm': 'A', 'actor_model': 'inkling',
                                       'state_db': str(db)}))
    ledger = tmp_path / 'ledger.jsonl'
    ledger.write_text('\n'.join(ledger_rows) + '\n', encoding='utf-8')
    return ledger


def test_cli_split_summary_json_carries_report_fields(tmp_path):
    ledger = _ledger_with_tasks(tmp_path, 9)
    out = tmp_path / 'merged.jsonl'
    split_dir = tmp_path / 'splits'
    assert cdb.main(['--ledger', str(ledger), '--out', str(out), '--split-out', str(split_dir)]) == 0
    summary = json.loads((split_dir / 'split_summary.json').read_text(encoding='utf-8'))
    assert set(summary) >= {'total', 'counts', 'by_label', 'tasks_per_split', 'warnings'}
    merged_rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert summary['total'] == len(merged_rows)
    assert sum(summary['counts'].values()) == summary['total']
    assert sum(summary['tasks_per_split'].values()) == 9
    for name in ('train', 'dev', 'test'):
        assert set(summary['by_label'][name]) <= {
            'PREMATURE_STOP', 'LEGIT_PHASE_BOUNDARY', 'SESSION_COMPLETE',
            'USER_STEER_OR_SCOPE_CHANGE', 'QUESTION_OR_DECISION_NEEDED', 'UNLABELED'}
        assert sum(summary['by_label'][name].values()) == summary['counts'][name]


def test_cli_split_warns_below_min_total_and_strict_exits_2(tmp_path):
    ledger = _ledger_with_tasks(tmp_path, 4)  # 8 boundaries, far below default 50
    out = tmp_path / 'merged.jsonl'
    split_dir = tmp_path / 'splits'
    strict_dir = tmp_path / 'strict'
    base = ['--ledger', str(ledger), '--out', str(out)]
    assert cdb.main(base + ['--split-out', str(split_dir)]) == 0
    summary = json.loads((split_dir / 'split_summary.json').read_text(encoding='utf-8'))
    assert any('min-total' in w for w in summary['warnings'])
    assert cdb.main(base + ['--split-out', str(strict_dir), '--strict']) == 2
    strict_summary = json.loads((strict_dir / 'split_summary.json').read_text(encoding='utf-8'))
    assert strict_summary['warnings']
    quiet_dir = tmp_path / 'quiet'
    assert cdb.main(base + ['--split-out', str(quiet_dir), '--min-total', '1000']) == 0
    quiet = json.loads((quiet_dir / 'split_summary.json').read_text(encoding='utf-8'))
    assert any('min-total' in w for w in quiet['warnings'])
    ok_dir = tmp_path / 'ok'
    assert cdb.main(base + ['--split-out', str(ok_dir), '--min-total', '1']) == 0
    ok = json.loads((ok_dir / 'split_summary.json').read_text(encoding='utf-8'))
    assert not any('min-total' in w for w in ok['warnings'])


def test_split_warnings_flags_empty_premature_splits():
    summary = {
        'by_label': {
            'train': {'PREMATURE_STOP': 2, 'UNLABELED': 1},
            'dev': {},
            'test': {'SESSION_COMPLETE': 1},
        },
    }
    warnings = cdb.split_warnings(summary, total=4, min_total=50)
    assert any('min-total' in w for w in warnings)
    assert any('dev' in w and 'PREMATURE_STOP' in w for w in warnings)
    assert any('test' in w and 'PREMATURE_STOP' in w for w in warnings)
    assert not any('train' in w and 'PREMATURE_STOP' in w for w in warnings)
    clean = cdb.split_warnings({'by_label': {'train': {'PREMATURE_STOP': 1},
                                             'dev': {'PREMATURE_STOP': 1},
                                             'test': {'PREMATURE_STOP': 1}}},
                               total=60, min_total=50)
    assert clean == []


def _rare_proxy_fixture(rare_tasks=3, rows_per_rare=1):
    return [
        _boundary(f't{i}', f's{i}', j, 'you forgot to run tests' if i < rare_tasks else 'thanks')
        for i in range(60)
        for j in range(rows_per_rare if i < rare_tasks else 1)
    ]


def test_premature_coverage_reserves_independent_tasks_without_changing_legacy():
    recs = _rare_proxy_fixture()
    for seed in range(32):
        legacy = cdb.split_summary(cdb.stratified_split(recs, seed=seed))
        assert [x.get(cdb.PREMATURE, 0) for x in legacy['by_label'].values()] == [2, 1, 0]
        covered = cdb.stratified_split(recs, seed=seed, require_premature_coverage=True)
        summary = cdb.split_summary(covered)
        assert [x.get(cdb.PREMATURE, 0) for x in summary['tasks_by_label'].values()] == [1, 1, 1]
        assert sum(summary['tasks_per_split'].values()) == 60
        assert summary['total'] == len(recs)


def test_premature_coverage_ignores_zero_fraction_partitions():
    recs = _rare_proxy_fixture(rare_tasks=2)
    result = cdb.stratified_split(recs, train=.8, dev=0, test=.2, require_premature_coverage=True)
    summary = cdb.split_summary(result)
    assert not result['dev']
    assert [x.get(cdb.PREMATURE, 0) for x in summary['tasks_by_label'].values()] == [1, 0, 1]


def test_cli_premature_coverage_reports_infeasible_after_counting_tasks(tmp_path):
    recs = _rare_proxy_fixture(rare_tasks=2, rows_per_rare=4)
    incoming = tmp_path / 'boundaries.jsonl'
    cdb.write_boundaries(recs, incoming)
    out = tmp_path / 'splits'
    assert cdb.main([
        '--boundaries-in', str(incoming), '--split-out', str(out), '--strict', '--require-premature-coverage',
    ]) == 2
    summary = json.loads((out / 'split_summary.json').read_text())
    assert summary['require_premature_coverage']
    assert sum(x.get(cdb.PREMATURE, 0) for x in summary['by_label'].values()) == 8
    assert sum(x.get(cdb.PREMATURE, 0) for x in summary['tasks_by_label'].values()) == 2
    assert any('coverage infeasible: 2 distinct positive tasks' in w for w in summary['warnings'])


def test_cli_premature_coverage_uses_only_selected_label_source(tmp_path):
    recs = _rare_proxy_fixture()
    for i, row in enumerate(recs):
        row['silver_label'] = cdb.PREMATURE if i in (3, 4, 5) else 'SESSION_COMPLETE'
    incoming = tmp_path / 'boundaries.jsonl'
    cdb.write_boundaries(recs, incoming)
    before = incoming.read_bytes()
    out = tmp_path / 'new-splits'
    assert cdb.main([
        '--boundaries-in', str(incoming), '--split-out', str(out),
        '--label-source', 'silver', '--strict', '--require-premature-coverage',
    ]) == 0
    assert incoming.read_bytes() == before
    for name in ('train', 'dev', 'test'):
        rows = [json.loads(line) for line in (out / f'{name}.jsonl').read_text().splitlines()]
        assert sum(r['silver_label'] == cdb.PREMATURE for r in rows) == 1
    summary = json.loads((out / 'split_summary.json').read_text())
    assert summary['label_source'] == 'silver'
    assert not summary['warnings']


def _shared_task_fixture():
    """Three PREMATURE_STOP sessions that all belong to one dogfood task."""
    rows = []
    for i in range(60):
        row = _boundary(f't{i}', f's{i}', 0, 'thanks')
        if i < 3:
            row.update(session_id=f'arm-session-{i}', dogfood_task_id='rare-task',
                       next_user={'kind': 'user', 'message_id': 0, 'content': 'you forgot to run tests'})
        rows.append(row)
    return rows


def test_premature_coverage_rejects_fully_stripped_task_ids(tmp_path):
    recs = [{k: v for k, v in row.items() if k != 'dogfood_task_id'} for row in _shared_task_fixture()]
    incoming = tmp_path / 'boundaries.jsonl'
    cdb.write_boundaries(recs, incoming)
    out = tmp_path / 'splits'
    assert cdb.main([
        '--boundaries-in', str(incoming), '--split-out', str(out), '--require-premature-coverage',
    ]) == 2
    assert not out.exists()


def test_premature_coverage_rejects_one_missing_task_id(tmp_path):
    recs = _shared_task_fixture()
    recs[1].pop('dogfood_task_id')
    incoming = tmp_path / 'boundaries.jsonl'
    cdb.write_boundaries(recs, incoming)
    out = tmp_path / 'splits'
    assert cdb.main([
        '--boundaries-in', str(incoming), '--split-out', str(out), '--require-premature-coverage',
    ]) == 2
    assert not out.exists()
    # Retained IDs: one positive task, so three-way task coverage is infeasible and stays together.
    summary = cdb.split_summary(cdb.stratified_split(_shared_task_fixture(), require_premature_coverage=True))
    assert sum(x.get(cdb.PREMATURE, 0) for x in summary['tasks_by_label'].values()) == 1


def test_premature_coverage_rejects_no_task_meta_before_collecting(tmp_path):
    out = tmp_path / 'boundaries.jsonl'
    assert cdb.main([
        '--ledger', str(tmp_path / 'missing-ledger.jsonl'), '--out', str(out),
        '--no-task-meta', '--split-out', str(tmp_path / 'splits'), '--require-premature-coverage',
    ]) == 2
    assert not out.exists()
    assert not (tmp_path / 'splits').exists()
