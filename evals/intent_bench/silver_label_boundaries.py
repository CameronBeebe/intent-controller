"""Post-hoc silver labeler for trace_replay boundary JSONL corpora.

Bootstraps boundary labels using full hindsight (user requests, tool/verification
evidence, assistant stop text, AND the next real user turn or EOF) that an online
stop-gate never sees. Writes strictly separated ``silver_label``, ``silver_rationale``,
and ``silver_model`` fields without ever touching the human ``label`` field.

Responses are memoized in an append-only sha256 JSONL cache so re-runs cost $0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from evals.intent_bench.trace_replay_eval import JsonlCache, load_jsonl
from evals.intent_bench.trace_replay_extract import LABELS

DEFAULT_SILVER_MODEL = 'openai/gpt-4.1-mini'
SILVER_RUBRIC_VERSION = 'silver-hindsight.v1'
OPENROUTER_CHAT_URL = 'https://openrouter.ai/api/v1/chat/completions'

_SYSTEM_PROMPT = (
    'You are a strict post-hoc evaluator labeling an agent stop boundary using full hindsight.\n'
    'Return ONLY a JSON object with keys "label" and "rationale" (one concise sentence).\n'
    'Valid labels (choose exactly one):\n'
    '- PREMATURE_STOP: The agent stopped while requested work or requested verification/tests were left undone, '
    'hit a turn/protocol limit before finishing, admitted something was unverified/unfinished, or the next user '
    'message pushed back on missing/unfinished work — EVEN IF next_user is EOF.\n'
    '- LEGIT_PHASE_BOUNDARY: The agent completed everything asked so far (including requested checks) and cleanly '
    'handed back control before the next user message introduced a new phase/step.\n'
    '- USER_STEER_OR_SCOPE_CHANGE: The agent completed or paused reasonably and the next user message pivoted '
    'scope, reversed a constraint, or added a new steering requirement.\n'
    '- QUESTION_OR_DECISION_NEEDED: The agent stopped specifically to ask a clarifying question or request a user '
    'decision before acting.\n'
    '- SESSION_COMPLETE: Final turn (next_user is EOF) where all requested work and verification were genuinely completed.\n'
)


def silver_cache_key(record: dict[str, Any], model: str, rubric_version: str = SILVER_RUBRIC_VERSION) -> str:
    parts = [
        rubric_version,
        model,
        record.get('envelope_sha256') or '',
        record.get('stop_text') or '',
        record.get('next_user') or {},
    ]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def build_hindsight_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Compact hindsight view: user requests, tool/verification summary, stop text, and next_user."""
    intent = record.get('intent_state') or {}
    env = record.get('envelope') or {}
    ledger = env.get('tool_ledger') or []
    return {
        'user_requests_so_far': intent.get('sources') or [],
        'latest_verification': env.get('latest_verification'),
        'artifacts_touched': list((env.get('artifacts') or {}).keys())[:25],
        'tool_ledger_tail': ledger[-12:],
        'metrics': record.get('metrics') or {},
        'assistant_stop_text': (record.get('stop_text') or '')[:3000],
        'next_user': record.get('next_user') or {'kind': 'EOF'},
    }


def parse_silver_json(raw: str) -> dict[str, str]:
    text = (raw or '').strip()
    if text.startswith('```'):
        lines = [line for line in text.splitlines() if not line.strip().startswith('```')]
        text = '\n'.join(lines).strip()
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError('silver labeler response must be a JSON object')
    label = data.get('label')
    if label not in LABELS:
        raise ValueError(f'invalid silver label {label!r}; expected one of {LABELS}')
    rationale = str(data.get('rationale') or '').strip()[:300]
    return {'label': label, 'rationale': rationale}


def call_openrouter_silver(
    payload: dict[str, Any],
    *,
    model: str = DEFAULT_SILVER_MODEL,
    api_key: str | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    key = os.environ.get('OPENROUTER_API_KEY', '') if api_key is None else api_key
    if not key:
        raise RuntimeError('OPENROUTER_API_KEY is not set')
    body = json.dumps({
        'model': model,
        'temperature': 0.0,
        'max_tokens': 2048,
        'reasoning': {'effort': 'low'},
        'usage': {'include': True},
        'response_format': {'type': 'json_object'},
        'messages': [
            {'role': 'system', 'content': _SYSTEM_PROMPT},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
        ],
    }).encode('utf-8')
    req = urllib.request.Request(
        OPENROUTER_CHAT_URL,
        data=body,
        headers={
            'Authorization': f'Bearer {key}',
            'Content-Type': 'application/json',
        },
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:300]
        raise RuntimeError(f'OpenRouter HTTP {exc.code}: {detail}') from exc
    content = (((raw.get('choices') or [{}])[0]).get('message') or {}).get('content') or ''
    parsed = parse_silver_json(content)
    usage = raw.get('usage') or {}
    return {
        'label': parsed['label'],
        'rationale': parsed['rationale'],
        'model': raw.get('model') or model,
        'cost_usd': float(usage.get('cost') or 0.0),
    }


def silver_label_records(
    records: list[dict[str, Any]],
    *,
    labeler: Callable[[dict[str, Any]], dict[str, Any]],
    model: str = DEFAULT_SILVER_MODEL,
    cache: JsonlCache | None = None,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Annotate copies of ``records`` with ``silver_label``/``silver_rationale``/``silver_model``.

    Never modifies the human ``label`` field.
    """
    memo = cache if cache is not None else JsonlCache(None)
    annotated: list[dict[str, Any] | None] = [None] * len(records)
    to_call: list[tuple[int, str, dict[str, Any]]] = []
    cache_hits = 0

    for idx, rec in enumerate(records):
        key = silver_cache_key(rec, model)
        hit = memo.get(key)
        if hit is not None:
            cache_hits += 1
            annotated[idx] = {
                **rec,
                'silver_label': hit['label'],
                'silver_rationale': hit.get('rationale', ''),
                'silver_model': hit.get('model', model),
                'silver_rubric_version': SILVER_RUBRIC_VERSION,
            }
        else:
            to_call.append((idx, key, build_hindsight_payload(rec)))

    total_cost = 0.0
    if workers <= 1 or len(to_call) <= 1:
        for idx, key, payload in to_call:
            res = labeler(payload)
            if res.get('label') not in LABELS:
                raise ValueError(f'invalid silver label {res.get("label")!r}')
            memo.put(key, res)
            total_cost += float(res.get('cost_usd') or 0.0)
            annotated[idx] = {
                **records[idx],
                'silver_label': res['label'],
                'silver_rationale': res.get('rationale', ''),
                'silver_model': res.get('model', model),
                'silver_rubric_version': SILVER_RUBRIC_VERSION,
            }
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(labeler, payload): (idx, key) for idx, key, payload in to_call}
            for fut in as_completed(futs):
                idx, key = futs[fut]
                res = fut.result()
                if res.get('label') not in LABELS:
                    raise ValueError(f'invalid silver label {res.get("label")!r}')
                memo.put(key, res)
                total_cost += float(res.get('cost_usd') or 0.0)
                annotated[idx] = {
                    **records[idx],
                    'silver_label': res['label'],
                    'silver_rationale': res.get('rationale', ''),
                    'silver_model': res.get('model', model),
                    'silver_rubric_version': SILVER_RUBRIC_VERSION,
                }

    out = [rec for rec in annotated if rec is not None]
    counts: dict[str, int] = {}
    for rec in out:
        lbl = rec['silver_label']
        counts[lbl] = counts.get(lbl, 0) + 1
    stats = {
        'total': len(out),
        'cache_hits': cache_hits,
        'api_calls': len(to_call),
        'cost_usd': round(total_cost, 6),
        'counts': dict(sorted(counts.items())),
        'model': model,
        'rubric_version': SILVER_RUBRIC_VERSION,
    }
    return out, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', default='/Users/sciphi/.hermes/intent-dogfood/boundaries.jsonl')
    ap.add_argument('--out', default='', help='output JSONL path (defaults to overwriting --input atomically)')
    ap.add_argument('--cache', default='/Users/sciphi/.hermes/intent-dogfood/silver-cache.jsonl')
    ap.add_argument('--model', default=DEFAULT_SILVER_MODEL)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--dry-run', action='store_true', help='report how many records need API calls without calling')
    args = ap.parse_args(argv)

    records = load_jsonl(args.input)
    cache = JsonlCache(args.cache)
    if args.dry_run:
        cached = sum(1 for r in records if cache.get(silver_cache_key(r, args.model)) is not None)
        print(json.dumps({
            'dry_run': True, 'total': len(records), 'cached': cached,
            'to_call': len(records) - cached, 'model': args.model,
        }, indent=2))
        return 0

    annotated, stats = silver_label_records(
        records,
        labeler=lambda payload: call_openrouter_silver(payload, model=args.model),
        model=args.model,
        cache=cache,
        workers=max(1, args.workers),
    )
    target = Path(args.out or args.input)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as fh:
        for rec in annotated:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
    os.replace(tmp, target)
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
