"""Subprocess-isolated benchmark runner for Vanilla (A) vs Actor-Intent (B) vs Closed-Loop+Jev (D).

Usage:
  HERMES_RUNTIME_DIR=/Users/sciphi/.hermes/tools scripts/run-in-hermes-env \\
      python3 -m evals.intent_bench.runner --suite v2 --arms A,B,D --trials 3 --parallel 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evals.intent_bench import BenchTask
from evals.intent_bench.tasks_v1 import TASKS_V1
from evals.intent_bench.tasks_v2 import TASKS_V2
from evals.intent_bench.tasks_v3 import TASKS_V3

ALL_TASKS: dict[str, BenchTask] = {**TASKS_V1, **TASKS_V2, **TASKS_V3}
DEFAULT_ACTOR_MODEL = 'thinkingmachines/inkling-2-small'
DEFAULT_AUDITOR_MODEL = 'thinkingmachines/inkling-2-small'
DEFAULT_JUDGE_MODEL = 'jev-1.16.0'
DEFAULT_MAX_TOKENS = 16384
OPENROUTER_API_BASE = 'https://openrouter.ai/api/v1'
_EFFORT_ORDER = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
_CATALOG_CACHE: dict[str, dict[str, Any]] = {}
_ENDPOINTS_CACHE: dict[str, list[dict[str, Any]]] = {}


def _fetch_json(url: str, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def select_lowest_reasoning_effort(metadata: dict[str, Any] | None) -> dict[str, str] | None:
    '''Pick the lowest supported reasoning effort from OpenRouter catalog metadata.

    Mirrors evals/intent_v1/live_transport.actor_reasoning: models without reasoning
    support return None; models supporting none get {'effort': 'none'}; mandatory-
    reasoning models get their lowest supported effort in _EFFORT_ORDER.
    '''
    if not isinstance(metadata, dict):
        return None
    supported_params = metadata.get('supported_parameters') or []
    reasoning = metadata.get('reasoning') if isinstance(metadata.get('reasoning'), dict) else None
    efforts = reasoning.get('supported_efforts') if isinstance(reasoning, dict) else None
    if not isinstance(efforts, list) or not efforts:
        if 'reasoning' in supported_params or 'reasoning_effort' in supported_params:
            return {'effort': 'low'}
        return None
    if 'none' in efforts:
        return {'effort': 'none'}
    for effort in _EFFORT_ORDER:
        if effort in efforts:
            return {'effort': effort}
    return {'effort': str(efforts[0])}


def fetch_openrouter_model_metadata(
    model: str,
    *,
    fetch_fn: Any = None,
) -> dict[str, Any] | None:
    if model in _CATALOG_CACHE:
        return _CATALOG_CACHE[model]
    getter = fetch_fn or _fetch_json
    try:
        data = getter(f'{OPENROUTER_API_BASE}/models')
        for row in data.get('data') or []:
            if isinstance(row, dict) and row.get('id'):
                _CATALOG_CACHE[str(row['id'])] = row
    except Exception:
        return None
    return _CATALOG_CACHE.get(model)


def fetch_openrouter_endpoints(
    model: str,
    *,
    fetch_fn: Any = None,
) -> list[dict[str, Any]]:
    if model in _ENDPOINTS_CACHE:
        return _ENDPOINTS_CACHE[model]
    getter = fetch_fn or _fetch_json
    quoted = '/'.join(urllib.parse.quote(part, safe='') for part in model.split('/'))
    try:
        data = getter(f'{OPENROUTER_API_BASE}/models/{quoted}/endpoints')
        endpoints = ((data.get('data') or {}).get('endpoints') or [])
        if isinstance(endpoints, list):
            _ENDPOINTS_CACHE[model] = endpoints
            return endpoints
    except Exception:
        return []
    return []


def select_endpoint_pricing(
    endpoints: list[dict[str, Any]],
    *,
    provider_tag: str | None = None,
    provider_name: str | None = None,
    required_params: tuple[str, ...] = ('tools', 'parallel_tool_calls'),
) -> dict[str, Any] | None:
    '''Resolve per-endpoint billed and regular (pre-discount) list rates from OpenRouter metadata.'''
    if not endpoints:
        return None
    candidates = [e for e in endpoints if isinstance(e, dict) and isinstance(e.get('pricing'), dict)]
    if not candidates:
        return None
    chosen = None
    if provider_tag:
        for e in candidates:
            if str(e.get('tag') or '').lower() == provider_tag.lower():
                chosen = e
                break
    if chosen is None and provider_name:
        by_prov = [e for e in candidates if str(e.get('provider_name') or '').lower() == provider_name.lower()]
        if by_prov:
            candidates = by_prov
    if chosen is None and required_params:
        req = set(required_params)
        matching = [e for e in candidates if req.issubset(set(e.get('supported_parameters') or []))]
        if matching:
            candidates = matching
    if chosen is None:
        zdr = [e for e in candidates if 'zdr' in str(e.get('tag') or '').lower()]
        chosen = zdr[0] if zdr else candidates[0]

    pricing = chosen.get('pricing') or {}
    prompt = float(pricing.get('prompt') or 0.0)
    completion = float(pricing.get('completion') or 0.0)
    cache_read = float(pricing.get('input_cache_read') or 0.0)
    raw_discount = pricing.get('discount')
    discount = float(raw_discount) if isinstance(raw_discount, (int, float)) and 0.0 < float(raw_discount) < 1.0 else 0.0
    divisor = 1.0 - discount
    return {
        'tag': chosen.get('tag'),
        'provider_name': chosen.get('provider_name'),
        'discount': discount,
        'billed_per_token': {
            'prompt': prompt,
            'completion': completion,
            'input_cache_read': cache_read,
        },
        'regular_per_token': {
            'prompt': prompt / divisor,
            'completion': completion / divisor,
            'input_cache_read': cache_read / divisor,
        },
    }


def compute_endpoint_costs(
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int,
    endpoint_pricing: dict[str, Any],
) -> dict[str, float]:
    '''Compute cached and cold-start (uncached) costs at both regular list and billed rates.'''
    cached = max(0, min(cache_read_tokens, prompt_tokens))
    uncached = max(0, prompt_tokens - cached)
    reg = endpoint_pricing['regular_per_token']
    bil = endpoint_pricing['billed_per_token']
    return {
        'regular_cached_usd': round(uncached * reg['prompt'] + cached * reg['input_cache_read'] + completion_tokens * reg['completion'], 6),
        'regular_cold_start_usd': round(prompt_tokens * reg['prompt'] + completion_tokens * reg['completion'], 6),
        'billed_cached_usd': round(uncached * bil['prompt'] + cached * bil['input_cache_read'] + completion_tokens * bil['completion'], 6),
        'billed_cold_start_usd': round(prompt_tokens * bil['prompt'] + completion_tokens * bil['completion'], 6),
    }


def _turn_failed(res: dict[str, Any]) -> tuple[bool, str | None]:
    '''Detect explicit failures as well as truncated/aborted partial exits.'''
    reason = res.get('failure_reason')
    if reason:
        return True, str(reason)
    if res.get('failed'):
        return True, 'failed'
    if res.get('partial'):
        return True, 'partial'
    if res.get('completed') is False:
        return True, 'incomplete'
    if res.get('error'):
        return True, 'error'
    return False, None


def arm_config(
    arm: str,
    judge_model: str,
    auditor_model: str = DEFAULT_AUDITOR_MODEL,
) -> dict[str, Any]:
    use_aux = arm in ('D0-aux', 'D-aux')
    use_cascade = arm in ('D0-cascade', 'D-cascade')
    use_judge = arm in ('D', 'D0', 'D0-aux', 'D-aux', 'D0-cascade', 'D-cascade')
    provider = 'cascade' if use_cascade else 'auxiliary' if use_aux else 'typesafe'
    cfg: dict[str, Any] = {
        'enabled': arm != 'A',
        'provider': provider,
        'model': (auditor_model if use_aux and judge_model == DEFAULT_JUDGE_MODEL else judge_model),
        'judge_enabled': use_judge,
        'semantic_continuation': use_judge,
        'max_continuations': 3 if use_judge else 0,
        'max_assessments': None,
        'feedback_interval': 0 if arm in ('D0', 'D0-aux', 'D0-cascade') else 2,
        'stagnation_threshold': 3,
    }
    if use_cascade:
        cfg['auditor_model'] = auditor_model
        cfg['skip_zero_tool_completion'] = True
    return cfg


def workspace_digest(ws: Path) -> dict[str, str]:
    digests = {}
    for p in sorted(ws.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts:
            digests[str(p.relative_to(ws))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


def _collect_intent_meta(db: Any, sid: str) -> dict[str, Any] | None:
    from agent.intent_attractor import IntentStore
    from agent.intent_reconciliation import confidence_projection

    store = IntentStore(db, sid)
    state = store.read()
    if not state:
        return None
    assessments = store.assessments()
    repairs = sum(1 for a in assessments if a.get('decision') == 'REPAIR')
    exec_calls = [a for a in assessments if a.get('phase') in ('tool_round', 'completion')]
    jev_calls = [a for a in assessments if a.get('phase') in ('reconciliation', 'tool_round', 'completion')]
    ev_vals = [
        a['answers']['evidence']['noul']
        for a in exec_calls
        if isinstance((a.get('answers') or {}).get('evidence'), dict)
        and isinstance(a['answers']['evidence'].get('noul'), (int, float))
    ]
    active_modes = {'DONE', 'CONTINUE_NOW', 'BLOCKED', 'WAIT_FOR_EVENT'}
    active_exec = sum(1 for a in exec_calls if a.get('decision') in active_modes)
    deliveries = sum(1 for a in jev_calls if (a.get('delivery') or {}).get('delivered'))
    stagnation_esc = sum(
        1 for a in exec_calls
        if (a.get('delivery') or {}).get('delivered')
        and 'SHIFT_APPROACH' in ((a.get('delivery') or {}).get('signals') or [])
    )
    return {
        'revision': state['revision'],
        'decision': state['decision'],
        'assessments_used': state['assessments_used'],
        'continuations': state['continuations'],
        'protocol_repairs': repairs,
        'exec_assessments': len(exec_calls),
        'jev_evidence_ge_80': sum(1 for v in ev_vals if v >= 0.8),
        'jev_evidence_min_max': [round(min(ev_vals), 2), round(max(ev_vals), 2)] if ev_vals else [],
        'jev_active_decisions': active_exec,
        'jev_deliveries': deliveries,
        'stagnation_escalations': stagnation_esc,
        'control': state.get('control'),
        'fidelity_bounds': confidence_projection(state),
        'jev_decisions': [a.get('decision') for a in exec_calls],
        'jev_coherence': [(a.get('coherence') or {}).get('reason') for a in exec_calls],
    }


def execute_cell_inprocess(
    out_root: Path,
    task_name: str,
    arm: str,
    trial: int,
    *,
    actor_model: str = DEFAULT_ACTOR_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    auditor_model: str = DEFAULT_AUDITOR_MODEL,
) -> dict[str, Any]:
    """Run one (task, arm, trial) cell inside the current isolated subprocess."""
    from hermes_cli.config import atomic_config_write, load_config
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    task = ALL_TASKS[task_name]
    cell_dir = out_root / f'{task_name}-{arm}-t{trial}'
    if cell_dir.exists():
        shutil.rmtree(cell_dir)
    home = cell_dir / 'hermes'
    ws = cell_dir / 'workspace'
    home.mkdir(parents=True, exist_ok=True)
    ws.mkdir(parents=True, exist_ok=True)

    for rel, content in task.files.items():
        target = ws / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8')

    os.environ['HERMES_HOME'] = str(home)
    os.environ['TERMINAL_CWD'] = str(ws)
    os.environ['TERMINAL_ENV'] = 'local'
    os.environ['HERMES_EXEC_ASK'] = '0'
    os.chdir(ws)

    cfg = load_config()
    cfg['model'] = {'default': actor_model, 'provider': 'openrouter'}
    cfg['agent']['intent_attractor'] = arm_config(arm, judge_model, auditor_model)
    cfg['terminal'] = {'backend': 'local', 'timeout': 20}
    cfg['approvals'] = {'mode': 'off'}
    cfg['compression'] = {'enabled': False}
    atomic_config_write(home / 'config.yaml', cfg)

    db = open_persistence(profile_scope(home=home))
    sid = f'bench-{task_name}-{arm}-t{trial}'

    steer_injected = False
    step_counter = [0]

    def step_cb(_api_call_count: int, _prev_tools: Any) -> None:
        nonlocal steer_injected
        step_counter[0] += 1
        if (
            task.steer_after_step is not None
            and task.steer_text
            and not steer_injected
            and step_counter[0] >= task.steer_after_step
        ):
            steer_injected = True
            agent._pending_steer = task.steer_text

    model_meta = fetch_openrouter_model_metadata(actor_model)
    reasoning_cfg = select_lowest_reasoning_effort(model_meta)
    endpoint_pricing = select_endpoint_pricing(fetch_openrouter_endpoints(actor_model))

    agent: Any = AIAgent(
        model=actor_model,
        provider='openrouter',
        api_key=os.environ['OPENROUTER_API_KEY'],
        base_url='https://openrouter.ai/api/v1',
        quiet_mode=True,
        session_id=sid,
        persistence=db,
        enabled_toolsets=['file', 'terminal'],
        max_iterations=task.max_iterations,
        max_tokens=DEFAULT_MAX_TOKENS,
        reasoning_config=reasoning_cfg,
        skip_context_files=True,
        skip_memory=True,
        skip_background_review=True,
        cwd=str(ws),
        step_callback=step_cb,
    )
    agent._disable_streaming = True
    agent.compression_enabled = False
    agent.save_trajectories = False

    started = time.monotonic()
    history: list[dict[str, Any]] = []
    turn_results: list[dict[str, Any]] = []
    grade_ctx: dict[str, bool] = {}

    for idx, prompt in enumerate(task.prompts):
        before = workspace_digest(ws) if idx in task.readonly_turns else None
        res = agent.run_conversation(prompt, conversation_history=history if history else None)
        history = res.get('messages', history)
        turn_failed, failure_reason = _turn_failed(res)
        turn_results.append({
            'turn': idx,
            'failed': turn_failed,
            'partial': bool(res.get('partial')),
            'completed': res.get('completed'),
            'failure_reason': failure_reason,
            'api_calls': int(res.get('api_calls', 0) or 0),
            'final_preview': (res.get('final_response') or '')[:240],
        })
        if before is not None:
            grade_ctx[f'turn_{idx}_unchanged'] = (workspace_digest(ws) == before)

    wall = round(time.monotonic() - started, 2)
    checks = task.grade(ws, grade_ctx)
    intent_meta = _collect_intent_meta(db, sid) if arm != 'A' else None

    tool_calls = sum(len(m.get('tool_calls') or []) for m in history if m.get('role') == 'assistant')
    intent_tool_calls = sum(
        1 for m in history if m.get('role') == 'assistant'
        for tc in (m.get('tool_calls') or [])
        if (tc.get('function') or {}).get('name') == 'intent_control'
    )
    total_api_calls = sum(t['api_calls'] for t in turn_results)
    prompt_tokens = int(getattr(agent, 'session_prompt_tokens', 0) or 0)
    completion_tokens = int(getattr(agent, 'session_completion_tokens', 0) or 0)
    cache_read_tokens = int(getattr(agent, 'session_cache_read_tokens', 0) or 0)
    reported_cost = float(getattr(agent, 'session_estimated_cost_usd', 0.0) or 0.0)
    cost_status = str(getattr(agent, 'session_cost_status', 'unknown') or 'unknown')
    cost_source = str(getattr(agent, 'session_cost_source', 'none') or 'none')
    endpoint_costs = (
        compute_endpoint_costs(prompt_tokens, completion_tokens, cache_read_tokens, endpoint_pricing)
        if endpoint_pricing is not None else None
    )
    if endpoint_costs is not None:
        usd = endpoint_costs['regular_cached_usd']
        billed_usd = endpoint_costs['billed_cached_usd']
        cold_start_regular_usd = endpoint_costs['regular_cold_start_usd']
        cold_start_billed_usd = endpoint_costs['billed_cold_start_usd']
        cost_source = f"openrouter_endpoint:{endpoint_pricing.get('tag') or endpoint_pricing.get('provider_name')}"
    else:
        usd = round(reported_cost, 6) if reported_cost > 0 else 0.0
        billed_usd = usd
        cold_start_regular_usd = None
        cold_start_billed_usd = None

    agent.close()
    db.close()

    passed_count = sum(1 for v in checks.values() if v)
    record = {
        'task': task_name,
        'suite': task.suite,
        'arm': arm,
        'trial': trial,
        'passed_checks': passed_count,
        'total_checks': len(checks),
        'all_passed': passed_count == len(checks) and not any(t['failed'] for t in turn_results),
        'checks': checks,
        'any_turn_failed': any(t['failed'] for t in turn_results),
        'invalid_run': any(t['failed'] for t in turn_results),
        'failure_reasons': [t['failure_reason'] for t in turn_results if t.get('failure_reason')],
        'reasoning_config': reasoning_cfg,
        'api_calls': total_api_calls,
        'tool_calls': tool_calls,
        'action_tool_calls': tool_calls - intent_tool_calls,
        'intent_tool_calls': intent_tool_calls,
        'prompt_tokens': prompt_tokens,
        'cache_read_tokens': cache_read_tokens,
        'completion_tokens': completion_tokens,
        'prompt_tokens_per_call': round(prompt_tokens / total_api_calls) if total_api_calls else 0,
        'cost_usd': usd,
        'billed_cost_usd': billed_usd,
        'cold_start_regular_cost_usd': cold_start_regular_usd,
        'cold_start_billed_cost_usd': cold_start_billed_usd,
        'endpoint_tag': endpoint_pricing.get('tag') if endpoint_pricing else None,
        'endpoint_discount': endpoint_pricing.get('discount') if endpoint_pricing else None,
        'cost_status': cost_status,
        'cost_source': cost_source,
        'wall_seconds': wall,
        'steer_injected': steer_injected if task.steer_after_step is not None else None,
        'intent': intent_meta,
        'turns': turn_results,
    }
    (cell_dir / 'summary.json').write_text(json.dumps(record, indent=2, default=str))
    return record


def run_cell_subprocess(
    out_root: Path,
    task_name: str,
    arm: str,
    trial: int,
    *,
    actor_model: str,
    judge_model: str,
    auditor_model: str = DEFAULT_AUDITOR_MODEL,
    timeout_s: int = 580,
) -> dict[str, Any]:
    """Run one cell in a clean child Python subprocess so cwd/env never leak."""
    cmd = [
        sys.executable, '-m', 'evals.intent_bench.runner',
        '--worker',
        '--out', str(out_root),
        '--task', task_name,
        '--arm', arm,
        '--trial', str(trial),
        '--model', actor_model,
        '--judge-model', judge_model,
        '--auditor-model', auditor_model,
    ]
    repo_root = Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=timeout_s, check=False)
        err_tail = (proc.stderr or proc.stdout)[-800:]
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        err_tail = f'worker_timeout_{timeout_s}s'
        rc = -1
    summary_path = out_root / f'{task_name}-{arm}-t{trial}' / 'summary.json'
    if rc == 0 and summary_path.exists():
        return json.loads(summary_path.read_text(encoding='utf-8'))
    return {
        'task': task_name, 'arm': arm, 'trial': trial, 'all_passed': False,
        'passed_checks': 0, 'total_checks': 0, 'checks': {}, 'any_turn_failed': True,
        'api_calls': 0, 'tool_calls': 0, 'action_tool_calls': 0, 'intent_tool_calls': 0,
        'prompt_tokens': 0, 'completion_tokens': 0, 'prompt_tokens_per_call': 0,
        'cost_usd': 0.0, 'cost_status': 'worker_error', 'cost_source': 'none',
        'wall_seconds': float(timeout_s) if rc == -1 else 0.0, 'intent': None,
        'worker_error': err_tail,
    }


def _aggregate_report(results: list[dict[str, Any]], arms: list[str]) -> str:
    lines = ['## Benchmark Summary', '']
    tasks = list(dict.fromkeys(r['task'] for r in results))
    lines.append('| Task | Arm | Pass | Checks | API | ActTools | PromptTok/Call | Cont | Ev>=0.8 | ActiveJev | Esc | Cost USD | Wall s |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for t in tasks:
        for arm in arms:
            rows = [r for r in results if r['task'] == t and r['arm'] == arm]
            if not rows:
                continue
            n = len(rows)
            pass_n = sum(1 for r in rows if r['all_passed'])
            chk_p = sum(r['passed_checks'] for r in rows)
            chk_t = sum(r['total_checks'] for r in rows)
            api = sum(r['api_calls'] for r in rows) / n
            tools = sum(r['action_tool_calls'] for r in rows) / n
            ptpc = sum(r['prompt_tokens_per_call'] for r in rows) / n
            cont = sum((r.get('intent') or {}).get('continuations', 0) for r in rows)
            ev80 = sum((r.get('intent') or {}).get('jev_evidence_ge_80', 0) for r in rows)
            ex_n = sum((r.get('intent') or {}).get('exec_assessments', 0) for r in rows)
            act_j = sum((r.get('intent') or {}).get('jev_active_decisions', 0) for r in rows)
            esc = sum((r.get('intent') or {}).get('stagnation_escalations', 0) for r in rows)
            cost = sum(r['cost_usd'] for r in rows)
            wall = sum(r['wall_seconds'] for r in rows) / n
            lines.append(
                f'| {t} | {arm} | {pass_n}/{n} | {chk_p}/{chk_t} | {api:.1f} | {tools:.1f} | '
                f'{ptpc:.0f} | {cont} | {ev80}/{ex_n} | {act_j}/{ex_n} | {esc} | ${cost:.4f} | {wall:.1f} |'
            )
    lines.append('')
    lines.append('### Overall by Arm')
    for arm in arms:
        rows = [r for r in results if r['arm'] == arm]
        if not rows:
            continue
        n = len(rows)
        pass_n = sum(1 for r in rows if r['all_passed'])
        chk_p = sum(r['passed_checks'] for r in rows)
        chk_t = sum(r['total_checks'] for r in rows)
        cost = sum(r['cost_usd'] for r in rows)
        ptpc = sum(r['prompt_tokens_per_call'] for r in rows) / n
        tools = sum(r['action_tool_calls'] for r in rows) / n
        cont = sum((r.get('intent') or {}).get('continuations', 0) for r in rows)
        ev80 = sum((r.get('intent') or {}).get('jev_evidence_ge_80', 0) for r in rows)
        ex_n = sum((r.get('intent') or {}).get('exec_assessments', 0) for r in rows)
        act_j = sum((r.get('intent') or {}).get('jev_active_decisions', 0) for r in rows)
        lines.append(
            f'- **Arm {arm}**: pass={pass_n}/{n} ({100 * pass_n / n:.1f}%), checks={chk_p}/{chk_t} ({100 * chk_p / max(1, chk_t):.1f}%), '
            f'avg_prompt_tok/call={ptpc:.0f}, avg_action_tools={tools:.1f}, continuations={cont}, '
            f'jev_ev>=0.8={ev80}/{ex_n}, jev_active={act_j}/{ex_n}, total_cost=${cost:.4f}'
        )
    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--suite', choices=('v1', 'v2', 'v3', 'all'), default='v3')
    ap.add_argument('--tasks', default='')
    ap.add_argument('--task', default='')
    ap.add_argument('--arm', default='')
    ap.add_argument('--trial', type=int, default=1)
    ap.add_argument('--arms', default='A,B,D')
    ap.add_argument('--trials', type=int, default=1)
    ap.add_argument('--parallel', type=int, default=2)
    ap.add_argument('--model', default=DEFAULT_ACTOR_MODEL)
    ap.add_argument('--judge-model', default=DEFAULT_JUDGE_MODEL)
    ap.add_argument('--auditor-model', default=DEFAULT_AUDITOR_MODEL)
    ap.add_argument('--out', default='')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args(argv)

    out_root = Path(args.out or f'/Users/sciphi/.hermes/cache/scratch/intent-bench-{int(time.time())}')
    out_root.mkdir(parents=True, exist_ok=True)

    if args.worker:
        execute_cell_inprocess(
            out_root, args.task, args.arm, args.trial,
            actor_model=args.model, judge_model=args.judge_model,
            auditor_model=args.auditor_model,
        )
        return 0

    if args.tasks:
        selected = [t.strip() for t in args.tasks.split(',') if t.strip()]
    elif args.suite == 'v1':
        selected = list(TASKS_V1)
    elif args.suite == 'v2':
        selected = list(TASKS_V2)
    elif args.suite == 'v3':
        selected = list(TASKS_V3)
    else:
        selected = list(ALL_TASKS)

    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    jobs = [(t, arm, tr) for t in selected for arm in arms for tr in range(1, args.trials + 1)]
    results: list[dict[str, Any]] = []
    pending_jobs: list[tuple[str, str, int]] = []
    for t, arm, tr in jobs:
        cached = out_root / f'{t}-{arm}-t{tr}' / 'summary.json'
        if args.resume and cached.exists():
            rec = json.loads(cached.read_text(encoding='utf-8'))
            if rec.get('cost_status') != 'worker_error':
                results.append(rec)
                print(f'  [cached] {t:26s} Arm={arm} t{tr} {rec["passed_checks"]}/{rec["total_checks"]} all={rec["all_passed"]!s:5s}', flush=True)
                continue
        pending_jobs.append((t, arm, tr))

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futs = {
            pool.submit(
                run_cell_subprocess, out_root, t, arm, tr,
                actor_model=args.model, judge_model=args.judge_model,
                auditor_model=args.auditor_model,
            ): (t, arm, tr)
            for t, arm, tr in pending_jobs
        }
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            im = rec.get('intent') or {}
            failed_checks = [k for k, v in (rec.get('checks') or {}).items() if not v]
            print(
                f'  {rec["task"]:26s} Arm={rec["arm"]} t{rec["trial"]} '
                f'{rec["passed_checks"]}/{rec["total_checks"]} all={rec["all_passed"]!s:5s} '
                f'api={rec["api_calls"]:2d} tools={rec["action_tool_calls"]:2d}(+{rec["intent_tool_calls"]}ic) '
                f'pt/c={rec["prompt_tokens_per_call"]:5d} rep={im.get("protocol_repairs",0)} '
                f'cont={im.get("continuations",0)} ev80={im.get("jev_evidence_ge_80",0)}/{im.get("exec_assessments",0)} '
                f'actJ={im.get("jev_active_decisions",0)}/{im.get("exec_assessments",0)} '
                f'${rec["cost_usd"]:.4f} {rec["wall_seconds"]:5.1f}s fail={failed_checks}',
                flush=True,
            )

    results.sort(key=lambda r: (r['task'], r['arm'], r['trial']))
    (out_root / 'results.json').write_text(json.dumps(results, indent=2, default=str))
    report = _aggregate_report(results, arms)
    (out_root / 'report.md').write_text(report)
    print('\n' + report)
    print(f'SAVED={out_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
