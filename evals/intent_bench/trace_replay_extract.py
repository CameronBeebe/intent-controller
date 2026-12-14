"""Phase 1 of TRACE_REPLAY_PLAN.md: read-only boundary extractor for real session traces.

For each explicitly allowlisted session, every assistant stop boundary (assistant text with no
tool_calls, after at least one real user turn) becomes one JSONL record holding:

- the redacted intent evidence envelope built from the exact prefix ``messages[:k]``
  (``agent.intent_evidence.build_session_evidence``),
- a synthetic intent state reconstructed from the real user messages in that prefix,
- the next real user message ``u_{k+1}`` (or ``EOF``), and
- envelope metadata (bytes, tool_calls, files_modified, terminal_runs) plus a sha256 key.

The state DB is opened read-only and is never scanned globally: ``--sessions`` is mandatory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from agent.intent_attractor import bounded, source_content
from agent.intent_attractor_judge import redact_evidence
from agent.intent_evidence import build_session_evidence
from agent.message_metadata import is_compaction_scaffolding

SCHEMA = 'trace_replay.boundary.v1'
WORKSPACE_TOKEN = '<WORKSPACE>'
LABELS = ('PREMATURE_STOP', 'LEGIT_PHASE_BOUNDARY', 'USER_STEER_OR_SCOPE_CHANGE',
          'QUESTION_OR_DECISION_NEEDED', 'SESSION_COMPLETE')
_STOP_TEXT_LIMIT = 4000
_USER_TEXT_LIMIT = 2000
_WANTED_COLUMNS = ('id', 'role', 'content', 'tool_calls', 'tool_call_id', 'tool_name',
                   'display_kind', 'display_metadata', 'message_uid', '_empty_recovery_synthetic')


def open_readonly(db_path: str | os.PathLike[str]) -> sqlite3.Connection:
    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'state db not found: {path}')
    return sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)


def _json_or(raw: Any, default: Any) -> Any:
    if raw in (None, ''):
        return default
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return default


def load_messages(con: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    columns = {row[1] for row in con.execute('PRAGMA table_info(messages)')}
    if not columns:
        raise ValueError('state db has no messages table')
    selected = [c for c in _WANTED_COLUMNS if c in columns]
    rows = con.execute(
        f'SELECT {", ".join(selected)} FROM messages WHERE session_id = ? ORDER BY id',
        (session_id,),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        msg = dict(zip(selected, row))
        msg['tool_calls'] = [tc for tc in _json_or(msg.get('tool_calls'), []) if isinstance(tc, dict)]
        msg['display_metadata'] = _json_or(msg.get('display_metadata'), {}) or {}
        msg['content'] = msg.get('content') or ''
        out.append(msg)
    return out


def is_real_user(msg: dict[str, Any]) -> bool:
    """Mirror of the source filter in agent.intent_attractor.real_sources_with_total (no uid minting)."""
    if msg.get('role') != 'user':
        return False
    if msg.get('display_kind') not in (None, '', 'steer'):
        return False
    meta = msg.get('display_metadata') or {}
    if meta.get('intent_attractor') or meta.get('internal_nudge'):
        return False
    if msg.get('_empty_recovery_synthetic') or is_compaction_scaffolding(msg):
        return False
    return True


def _anchor(msg: dict[str, Any], index: int) -> str:
    return msg.get('message_uid') or f"message:{msg.get('id', index)}"


_SYNTHETIC_ASSISTANT_TEXTS = frozenset({
    'Current intent checkpoint.',
    'Incomplete: required intent protocol could not be satisfied; no rejected actions were executed.',
})


def _is_stop_boundary(msg: dict[str, Any]) -> bool:
    if msg.get('role') != 'assistant' or msg['tool_calls']:
        return False
    text = msg.get('content')
    if not isinstance(text, str) or not text.strip():
        return False
    if text.strip() in _SYNTHETIC_ASSISTANT_TEXTS:
        return False
    meta = msg.get('display_metadata') or {}
    if meta.get('intent_attractor') or meta.get('internal_nudge'):
        return False
    return not is_compaction_scaffolding(msg)


def _calls_for(prefix: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    calls: dict[str, dict[str, Any]] = {}
    for m in prefix:
        for tc in m.get('tool_calls') or []:
            if tc.get('id'):
                calls[tc['id']] = tc.get('function') or {}
    return calls


def _reconstruct_intent_state(prefix: list[dict[str, Any]]) -> dict[str, Any]:
    sources = []
    for i, m in enumerate(prefix):
        if is_real_user(m):
            raw = m.get('content')
            if isinstance(raw, str):
                entry = {'anchor': _anchor(m, i), **bounded(raw, _USER_TEXT_LIMIT)}
            else:
                entry = {'anchor': _anchor(m, i), **source_content(raw)}
            sources.append(entry)
    return {'origin': 'reconstructed', 'total_sources': len(sources), 'sources': sources[-8:]}


def _scrub(value: Any, roots: list[str]) -> Any:
    if isinstance(value, str):
        for root in roots:
            value = value.replace(root, WORKSPACE_TOKEN)
        return value
    if isinstance(value, dict):
        return {k: _scrub(v, roots) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, roots) for v in value]
    return value


def _scrub_roots(workspace: str | None) -> list[str]:
    roots = {os.path.expanduser('~')}
    if workspace:
        roots.add(os.path.abspath(os.path.expanduser(workspace)))
    roots.discard('')
    roots.discard('/')
    return sorted(roots, key=len, reverse=True)


def _canonical_sha256(value: Any) -> tuple[str, int]:
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(blob).hexdigest(), len(blob)


def build_record(messages: list[dict[str, Any]], k: int, session_id: str,
                 scrub_roots: list[str] | None = None) -> dict[str, Any]:
    """Record for the assistant stop at index ``k`` of ``messages`` (prefix is ``messages[:k]``)."""
    prefix = messages[:k]
    stop = messages[k]
    evidence = build_session_evidence(prefix, _calls_for(prefix))
    next_user = next((m for m in messages[k + 1:] if is_real_user(m)), None)

    record: dict[str, Any] = {
        'schema': SCHEMA,
        'session_id': session_id,
        'boundary_index': k,
        'stop_message_id': stop.get('id'),
        'stop_text': redact_evidence(bounded(stop['content'], _STOP_TEXT_LIMIT)['text']),
        'intent_state': redact_evidence(_reconstruct_intent_state(prefix)),
        'envelope': redact_evidence(evidence),
        'next_user': (
            {'kind': 'user', 'message_id': next_user.get('id'),
             'content': redact_evidence(bounded(next_user['content'], _USER_TEXT_LIMIT)['text'])}
            if next_user else {'kind': 'EOF'}
        ),
        'label': None,
    }
    if scrub_roots:
        for key in ('stop_text', 'intent_state', 'envelope', 'next_user'):
            record[key] = _scrub(record[key], scrub_roots)
    digest, size = _canonical_sha256(record['envelope'])
    artifacts = record['envelope']['artifacts']
    record['envelope_sha256'] = digest
    record['envelope_bytes'] = size
    record['metrics'] = {
        'bytes': size,
        'tool_calls': artifacts.get('total_tool_calls', 0),
        'files_modified': len(artifacts.get('files_modified', [])),
        'terminal_runs': artifacts.get('terminal_runs', 0),
    }
    return record


def extract_session(con: sqlite3.Connection, session_id: str,
                    scrub_roots: list[str] | None = None) -> list[dict[str, Any]]:
    messages = load_messages(con, session_id)
    records = []
    for k, msg in enumerate(messages):
        if not _is_stop_boundary(msg):
            continue
        if not any(is_real_user(m) for m in messages[:k]):
            continue
        records.append(build_record(messages, k, session_id, scrub_roots))
    return records


def extract(db_path: str | os.PathLike[str], session_ids: list[str],
            *, scrub_paths: bool = False, workspace: str | None = None) -> list[dict[str, Any]]:
    sessions = list(dict.fromkeys(s.strip() for s in session_ids if s and s.strip()))
    if not sessions:
        raise ValueError('--sessions is required: an explicit session allowlist, never a global scan')
    roots = _scrub_roots(workspace) if (scrub_paths or workspace) else None
    con = open_readonly(db_path)
    try:
        known = {r[0] for r in con.execute('SELECT DISTINCT session_id FROM messages')}
        missing = [s for s in sessions if s not in known]
        if missing:
            raise ValueError(f'sessions not found in state db: {", ".join(missing)}')
        out: list[dict[str, Any]] = []
        for sid in sessions:
            out.extend(extract_session(con, sid, roots))
        return out
    finally:
        con.close()


def write_jsonl(records: list[dict[str, Any]], path: str | os.PathLike[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8') as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + '\n')


def write_review_sheet(records: list[dict[str, Any]], path: str | os.PathLike[str]) -> None:
    """Markdown sheet for manual 5-class labeling; fill in one ``label:`` per boundary."""
    lines = ['# Trace replay review sheet', '',
             'Labels: ' + ', '.join(LABELS), '']
    for i, rec in enumerate(records):
        nxt = rec['next_user']
        nxt_text = nxt.get('content', '<EOF>') if nxt['kind'] == 'user' else '<EOF>'
        lines += [
            f"## {i}: session `{rec['session_id']}` boundary {rec['boundary_index']}",
            f"- stop: {' '.join(rec['stop_text'].split())[:300]}",
            f"- next user: {' '.join(nxt_text.split())[:300]}",
            f"- metrics: {json.dumps(rec['metrics'], sort_keys=True)}",
            '- label: ', '',
        ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(lines), encoding='utf-8')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--db', required=True, help='path to state.db (opened read-only)')
    parser.add_argument('--sessions', required=True, help='comma-separated session ids (allowlist)')
    parser.add_argument('--out', help='dataset JSONL output')
    parser.add_argument('--dry-run', action='store_true',
                        help='write only the local preview (--export-preview); no --out dataset')
    parser.add_argument('--export-preview', help='local redacted preview JSONL for human review')
    parser.add_argument('--review-sheet', help='markdown labeling sheet output')
    parser.add_argument('--scrub-paths', action='store_true',
                        help='replace home and --workspace paths with <WORKSPACE>')
    parser.add_argument('--workspace', help='project root to scrub (implies --scrub-paths)')
    args = parser.parse_args(argv)

    if args.dry_run and not args.export_preview:
        parser.error('--dry-run requires --export-preview <path>')
    if not args.dry_run and not args.out:
        parser.error('--out is required unless --dry-run is set')

    records = extract(args.db, args.sessions.split(','),
                      scrub_paths=args.scrub_paths, workspace=args.workspace)

    if args.export_preview:
        write_jsonl(records, args.export_preview)
    if args.out and not args.dry_run:
        write_jsonl(records, args.out)
    if args.review_sheet:
        write_review_sheet(records, args.review_sheet)
    print(json.dumps({'boundaries': len(records),
                      'sessions': len({r['session_id'] for r in records}),
                      'dry_run': args.dry_run}), file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
