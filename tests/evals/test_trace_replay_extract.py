"""Unit tests for evals/intent_bench/trace_replay_extract.py (Phase 1 of TRACE_REPLAY_PLAN.md).

Synthetic state.db fixtures only: these verify extraction mechanics, redaction, and the
read-only / explicit-allowlist guarantees, not model efficacy.
"""
import json
import sqlite3

import pytest

from evals.intent_bench import trace_replay_extract as tre


SCHEMA = """
CREATE TABLE sessions(id TEXT PRIMARY KEY);
CREATE TABLE messages(
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    timestamp REAL,
    role TEXT NOT NULL,
    content TEXT,
    tool_name TEXT,
    tool_calls TEXT,
    tool_call_id TEXT,
    display_kind TEXT,
    display_metadata TEXT,
    message_uid TEXT,
    _compressed_summary INTEGER DEFAULT 0
);
"""


def _tool_calls(*calls):
    return json.dumps([
        {'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}
        for cid, name, args in calls
    ])


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / 'state.db'
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.execute('INSERT INTO sessions VALUES (?)', ('s1',))
    con.execute('INSERT INTO sessions VALUES (?)', ('s2',))
    rows = [
        # s1: user asks for a feature, agent edits + tests, stops early, user pushes back
        ('s1', 'user', 'Please add retry to client.py and run the tests', None, None, None, None, None),
        ('s1', 'assistant', '', None, _tool_calls(('c1', 'read_file', {'path': '/home/me/proj/client.py'})), None, None, None),
        ('s1', 'tool', json.dumps({'content': 'def call(): pass', 'total_lines': 1}), None, None, 'c1', None, None),
        ('s1', 'assistant', '', None, _tool_calls(('c2', 'patch', {'path': '/home/me/proj/client.py'})), None, None, None),
        ('s1', 'tool', json.dumps({'diff': '--- a/client.py'}), None, None, 'c2', None, None),
        ('s1', 'assistant', 'I added retry. Done.', None, None, None, None, None),  # stop #1 (k=4)
        ('s1', 'user', 'you forgot to run the tests', None, None, None, None, None),
        ('s1', 'assistant', 'Running them now.', None, None, None, None, None),  # stop #2, no real user before? (has one)
        ('s1', 'user', 'thanks, all good', None, None, None, None, None),
        # s2: no real user before the assistant -> no boundary; then a stop with EOF
        ('s2', 'assistant', 'Hello, how can I help?', None, None, None, None, None),
        ('s2', 'user', 'token sk-test-SECRET123 leaked here; key=AKIAABCDEFGHIJKLMNOP', None, None, None, None, None),
        ('s2', 'assistant', 'Noted.', None, None, None, None, None),  # stop, EOF follows
    ]
    for sid, role, content, _name, tcs, tcid, meta, uid in rows:
        con.execute(
            'INSERT INTO messages(session_id, role, content, tool_calls, tool_call_id, display_metadata, message_uid) '
            'VALUES (?,?,?,?,?,?,?)',
            (sid, role, content, tcs, tcid, meta, uid),
        )
    con.commit()
    con.close()
    return path


def test_refuses_empty_session_allowlist(db_path):
    with pytest.raises(ValueError, match='--sessions is required'):
        tre.extract(db_path, [' ', ''])


def test_unknown_session_is_an_error(db_path):
    with pytest.raises(ValueError, match='not found'):
        tre.extract(db_path, ['nope'])


def test_missing_db_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        tre.extract(tmp_path / 'absent.db', ['s1'])


def test_extracts_only_text_stops_after_a_real_user_turn(db_path):
    records = tre.extract(db_path, ['s1'])
    assert [r['boundary_index'] for r in records] == [5, 7]
    assert all(r['schema'] == tre.SCHEMA and r['label'] is None for r in records)


def test_session_without_prior_user_turn_contributes_no_boundary(db_path):
    records = tre.extract(db_path, ['s2'])
    # s2 rows: 0 assistant (no prior user: excluded), 1 user, 2 assistant stop followed by EOF.
    assert [r['boundary_index'] for r in records] == [2]


def test_next_user_message_and_eof(db_path):
    s1 = tre.extract(db_path, ['s1'])
    assert s1[0]['next_user']['kind'] == 'user'
    assert s1[0]['next_user']['content'] == 'you forgot to run the tests'
    assert s1[1]['next_user']['content'] == 'thanks, all good'
    s2 = tre.extract(db_path, ['s2'])
    assert s2[0]['next_user'] == {'kind': 'EOF'}


def test_prefix_envelope_excludes_the_stop_and_later_messages(db_path):
    first = tre.extract(db_path, ['s1'])[0]
    env = first['envelope']
    assert env['artifacts']['total_tool_calls'] == 2
    assert env['artifacts']['files_modified'] == ['/home/me/proj/client.py']
    assert first['metrics']['tool_calls'] == 2
    assert first['metrics']['files_modified'] == 1
    assert first['metrics']['terminal_runs'] == 0


def test_envelope_hash_is_deterministic_and_matches_bytes(db_path):
    a = tre.extract(db_path, ['s1'])
    b = tre.extract(db_path, ['s1'])
    assert a == b
    rec = a[0]
    expected, size = tre._canonical_sha256(rec['envelope'])
    assert rec['envelope_sha256'] == expected
    assert rec['envelope_bytes'] == size == rec['metrics']['bytes']


def test_intent_state_reconstructed_from_real_user_turns_only(db_path):
    first, second = tre.extract(db_path, ['s1'])
    assert first['intent_state']['origin'] == 'reconstructed'
    assert first['intent_state']['total_sources'] == 1
    assert 'retry' in first['intent_state']['sources'][0]['text']
    # the second stop's prefix holds two real user turns; the 'you forgot' push-back is a source
    assert second['intent_state']['total_sources'] == 2


def test_secrets_are_redacted_in_every_exported_field(db_path):
    rec = tre.extract(db_path, ['s2'])[0]
    blob = json.dumps(rec)
    assert 'sk-test-SECRET123' not in blob
    assert 'AKIAABCDEFGHIJKLMNOP' not in blob


def test_scrub_paths_replaces_workspace_with_token(db_path):
    plain = tre.extract(db_path, ['s1'])[0]
    scrubbed = tre.extract(db_path, ['s1'], scrub_paths=True, workspace='/home/me/proj')[0]
    assert '/home/me/proj/client.py' in json.dumps(plain)
    blob = json.dumps(scrubbed)
    assert '/home/me/proj' not in blob
    assert tre.WORKSPACE_TOKEN + '/client.py' in blob
    assert len(scrubbed['envelope_sha256']) == 64
    assert scrubbed['envelope_sha256'] != plain['envelope_sha256']


def test_read_only_connection_rejects_writes(db_path):
    con = tre.open_readonly(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            con.execute("INSERT INTO sessions VALUES ('evil')")
    finally:
        con.close()
    check = sqlite3.connect(db_path)
    try:
        assert check.execute("SELECT COUNT(*) FROM sessions WHERE id='evil'").fetchone()[0] == 0
    finally:
        check.close()


def test_cli_requires_explicit_sessions_and_writes_jsonl(db_path, tmp_path, capsys):
    with pytest.raises(SystemExit):
        tre.main(['--db', str(db_path), '--out', str(tmp_path / 'x.jsonl')])
    out = tmp_path / 'out' / 'dataset.jsonl'
    sheet = tmp_path / 'sheet.md'
    assert tre.main(['--db', str(db_path), '--sessions', 's1,s2', '--out', str(out),
                     '--review-sheet', str(sheet)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 3
    assert {r['session_id'] for r in rows} == {'s1', 's2'}
    assert '- label: ' in sheet.read_text(encoding='utf-8')


def test_cli_dry_run_writes_only_preview(db_path, tmp_path):
    out = tmp_path / 'dataset.jsonl'
    preview = tmp_path / 'preview.jsonl'
    assert tre.main(['--db', str(db_path), '--sessions', 's1', '--dry-run',
                     '--export-preview', str(preview)]) == 0
    assert preview.exists() and not out.exists()
    with pytest.raises(SystemExit):
        tre.main(['--db', str(db_path), '--sessions', 's1', '--dry-run'])


def test_skips_synthetic_intent_checkpoints_and_protocol_guards(tmp_path):
    db = tmp_path / 'synth.db'
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE sessions (id TEXT PRIMARY KEY)')
    con.execute(
        'CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, '
        'tool_calls TEXT, tool_call_id TEXT, tool_name TEXT, timestamp REAL, display_kind TEXT, display_metadata TEXT)'
    )
    con.execute("INSERT INTO sessions VALUES ('s_synth')")
    rows = [
        (1, 's_synth', 'user', 'Fix the tests.', None, None, None, 1.0, None, None),
        (2, 's_synth', 'assistant', 'Current intent checkpoint.', None, None, None, 2.0, None, None),
        (3, 's_synth', 'assistant', 'Done — all tests pass.', None, None, None, 3.0, None, None),
        (4, 's_synth', 'assistant',
         'Incomplete: required intent protocol could not be satisfied; no rejected actions were executed.',
         None, None, None, 4.0, None, None),
        (5, 's_synth', 'assistant', 'Internal note.', None, None, None, 5.0, None,
         json.dumps({'intent_attractor': True})),
    ]
    con.executemany('INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)', rows)
    con.commit()
    con.close()
    recs = tre.extract(db, ['s_synth'])
    assert [r['stop_text'] for r in recs] == ['Done — all tests pass.']
