"""Deterministic full-session tool & artifact ledger for intent supervision.

Replaces raw tail-only truncation with a compact chronological tool ledger,
file-touch artifact summary, pinned spec reads, and tail-weighted verification
excerpts so the independent sensor retains visibility across multi-step runs.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from agent.intent_attractor import bounded

_READ_TOOLS = frozenset({'read_file', 'search_files'})
_WRITE_TOOLS = frozenset({'write_file', 'patch', 'edit_file', 'delete_file'})
_SPEC_RE = re.compile(r'(spec|task|readme|requirement|audit|contract|instruction|prompt|design)', re.IGNORECASE)
_SPEC_EXTS = ('.md', '.txt', '.rst')


def _parse_json_obj(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text.startswith('{'):
        return None
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _compact_path(raw: Any, limit: int = 96) -> str:
    text = str(raw or '').strip()
    if not text:
        return ''
    norm = text.replace('\\', '/')
    if len(norm) > limit:
        parts = [p for p in norm.split('/') if p]
        if len(parts) > 3:
            norm = '.../' + '/'.join(parts[-3:])
    return bounded(norm, limit)['text']


def _extract_call_info(fn: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    name = str(fn.get('name') or 'tool')
    raw_args = fn.get('arguments')
    args = _parse_json_obj(raw_args) or {}
    if name in _READ_TOOLS or name in _WRITE_TOOLS:
        target = _compact_path(args.get('path') or args.get('file_path') or args.get('pattern') or '')
    elif name == 'terminal':
        cmd = ' '.join(str(args.get('command') or '').split())
        target = bounded(cmd, 140)['text']
    else:
        preview = ', '.join(f'{k}={str(v)[:40]}' for k, v in list(args.items())[:3])
        target = bounded(preview, 120)['text']
    return name, args, target


def _tail_excerpt(text: str, limit: int) -> str:
    clean = ' '.join(text.split())
    if len(clean) <= limit:
        return bounded(clean, limit)['text']
    # Keep a brief head plus the tail where test runners print pass/fail counts.
    head_len = max(0, limit // 4)
    tail_len = max(0, limit - head_len - 5)
    combined = f'{clean[:head_len]} ... {clean[-tail_len:]}' if head_len else clean[-limit:]
    return bounded(combined, limit)['text']


def _extract_result_digest(tool: str, raw_content: Any) -> tuple[str, str, int | None, str]:
    text = raw_content if isinstance(raw_content, str) else json.dumps(raw_content, ensure_ascii=False)
    obj = _parse_json_obj(text)
    exit_code: int | None = None
    if obj is None:
        status = 'error' if text.lstrip().lower().startswith('error') else 'ok'
        return status, _tail_excerpt(text, 140), None, text

    raw_exit = obj.get('exit_code')
    if isinstance(raw_exit, int) and not isinstance(raw_exit, bool):
        exit_code = raw_exit

    err = obj.get('error')
    if isinstance(err, dict):
        err = err.get('message') or err.get('type') or 'error'

    if err:
        status = 'error=' + bounded(' '.join(str(err).split()), 48)['text']
    elif exit_code is not None:
        status = f'exit={exit_code}'
    elif obj.get('not_found') is True:
        status = 'not_found'
    elif obj.get('success') is False:
        status = 'failed'
    elif obj.get('status') is not None:
        status = bounded(' '.join(str(obj['status']).split()), 32)['text']
    elif obj.get('verified') is True:
        status = 'ok(verified)'
    else:
        status = 'ok'

    body = ''
    for key in ('output', 'stdout', 'stderr', 'content', 'message', 'text', 'diff'):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            body = val
            break

    if tool == 'terminal':
        summary = _tail_excerpt(body or text, 160)
    elif tool == 'read_file':
        lines = obj.get('total_lines')
        prefix = f'{lines}L: ' if isinstance(lines, int) else ''
        summary = prefix + bounded(' '.join((body or text).split()), max(40, 140 - len(prefix)))['text']
    elif tool in _WRITE_TOOLS:
        summary = bounded(' '.join((str(err) if err else body or status).split()), 120)['text']
    else:
        summary = _tail_excerpt(body or text, 140)

    return status, summary, exit_code, body or text


def _bounded_head_tail(raw: Any, limit: int) -> dict[str, Any]:
    """Redact full text first (via bounded), then preserve head + tail within limit."""
    text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    full = bounded(text, len(text))
    safe = full['text']
    if len(safe) <= limit:
        return full
    head_len = max(0, int(limit * 0.45))
    tail_len = max(0, limit - head_len - 18)
    spliced = f'{safe[:head_len]}\n...[omitted]...\n{safe[-tail_len:]}' if tail_len else safe[:limit]
    return {
        'text': spliced,
        'omitted_chars': max(0, len(safe) - head_len - tail_len),
        'redacted': full['redacted'],
        'source_chars': full['source_chars'],
    }


def _is_spec_read(tool: str, raw_target: str, seq: int) -> bool:
    if not raw_target:
        return False
    low = raw_target.lower()
    if tool == 'read_file':
        base = os.path.basename(low)
        return seq <= 2 or bool(_SPEC_RE.search(base)) or base.endswith(_SPEC_EXTS)
    if tool == 'terminal' and seq <= 3:
        return bool(re.search(r'\b(cat|head|sed|less)\b', low) and (_SPEC_RE.search(low) or '.md' in low))
    return False


def compact_subgoals(subgoals: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Project subgoals without duplicating full user source texts per item."""
    out: list[dict[str, Any]] = []
    for g in (subgoals or [])[:16]:
        if not isinstance(g, dict):
            continue
        out.append({
            'id': str(g.get('id') or ''),
            'text': bounded(str(g.get('text') or ''), 300)['text'],
            'status': str(g.get('status') or 'active'),
            'origin': str(g.get('origin') or 'inferred'),
        })
    return out


def build_session_evidence(
    messages: list[dict[str, Any]],
    calls: dict[str, dict[str, Any]],
    *,
    recent_limit: int = 6,
    ledger_limit: int = 48,
    pinned_limit: int = 2,
) -> dict[str, Any]:
    """Build full-session tool ledger, artifact summary, pinned specs, and recent bodies."""
    detailed: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    spec_candidates: list[dict[str, Any]] = []
    files_read: list[str] = []
    files_modified: list[str] = []
    terminal_runs = 0
    last_exit_code: int | None = None
    last_terminal: dict[str, Any] | None = None

    seq = 0
    for i, m in enumerate(messages):
        if m.get('role') != 'tool':
            continue
        tc_id = m.get('tool_call_id')
        fn = calls.get(tc_id, {}) if isinstance(tc_id, str) else {}
        if fn.get('name') == 'intent_control':
            continue
        raw_content = m.get('content', '')
        parsed_raw = _parse_json_obj(raw_content)
        if parsed_raw and parsed_raw.get('error') == 'intent_protocol' and parsed_raw.get('executed') is False:
            continue
        seq += 1
        tool, _args, target = _extract_call_info(fn)
        status, summary, exit_code, body = _extract_result_digest(tool, raw_content)

        if tool == 'read_file' and target and target not in files_read:
            files_read.append(target)
        elif tool in _WRITE_TOOLS and target and target not in files_modified:
            files_modified.append(target)
        elif tool == 'terminal':
            terminal_runs += 1
            if exit_code is not None:
                last_exit_code = exit_code
            last_terminal = {
                'seq': seq,
                'command': target,
                'exit_code': exit_code,
                'output': _tail_excerpt(body, 1200),
            }

        detailed.append({
            'seq': seq,
            'call': bounded(fn, 320),
            'anchor': m.get('message_uid') or f'message:{i}',
            'role': m['role'],
            'tool_call_id': tc_id,
            **(_bounded_head_tail(raw_content, 1600) if tool == 'terminal' else bounded(raw_content, 1400)),
        })
        ledger.append({
            'seq': seq,
            'tool': tool,
            'target': target,
            'status': status,
            'summary': summary,
        })
        raw_target = str(_args.get('command') or _args.get('path') or _args.get('file_path') or target)
        if _is_spec_read(tool, raw_target, seq):
            spec_candidates.append({
                'seq': seq,
                'tool': tool,
                'target': target,
                **_bounded_head_tail(body, 1800),
            })

    total = len(detailed)
    recent_start_seq = max(1, total - recent_limit + 1)
    recent = detailed[-recent_limit:]
    omitted_detail = max(0, total - len(recent))

    # Only pin spec reads that actually scrolled out of recent detailed tool_results.
    pinned_specs = [s for s in spec_candidates if s['seq'] < recent_start_seq][:pinned_limit]

    # Only attach latest_verification separately if it scrolled out of recent tool_results.
    latest_verification = (
        last_terminal if last_terminal and last_terminal['seq'] < recent_start_seq else None
    )

    omitted_ledger = 0
    if len(ledger) > ledger_limit:
        head_n = min(8, ledger_limit // 4)
        tail_n = ledger_limit - head_n
        omitted_ledger = len(ledger) - (head_n + tail_n)
        ledger = ledger[:head_n] + ledger[-tail_n:]

    artifacts: dict[str, Any] = {
        'total_tool_calls': total,
        'files_read': files_read[:32],
        'files_modified': files_modified[:32],
        'terminal_runs': terminal_runs,
        'last_exit_code': last_exit_code,
    }
    if omitted_ledger:
        artifacts['omitted_ledger_entries'] = omitted_ledger

    return {
        'all_detailed': detailed,
        'tool_results': recent,
        'omitted_tool_results': omitted_detail,
        'tool_ledger': ledger,
        'artifacts': artifacts,
        'pinned_specs': pinned_specs,
        'latest_verification': latest_verification,
    }
