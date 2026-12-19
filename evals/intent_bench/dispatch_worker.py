"""Spawn isolated experimental intent-controller workers on real repos/worktrees.

Designed for lean orchestration: each worker runs in a clean subprocess with its
own HERMES_HOME and (for git repos) its own detached git worktree, then emits a
compact JSON summary + appends to a JSONL telemetry ledger.

Examples:
  # Single D0-cascade Inkling worker on a real repo task:
  HERMES_RUNTIME_DIR=/Users/sciphi/.hermes/tools scripts/run-in-hermes-env \\
    python3 -m evals.intent_bench.dispatch_worker \\
    --repo /Users/sciphi/Projects/intent-controller-pr \\
    --arms D0-cascade --model thinkingmachines/inkling-2-small \\
    --task-id trace-replay-p1 \\
    --prompt "Implement Phase 1 of evals/intent_bench/TRACE_REPLAY_PLAN.md ..."

  # Paired A/B (Vanilla vs D0-cascade) on identical git worktrees:
  ... --arms A,D0-cascade --verify-cmd "python3 -m unittest ..."
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evals.intent_bench.runner import DEFAULT_ACTOR_MODEL, DEFAULT_JUDGE_MODEL, _collect_intent_meta, arm_config


def _collect_completion_details(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(
            'SELECT value FROM state_meta WHERE key LIKE "%assessment%" ORDER BY key'
        ).fetchall()
    finally:
        con.close()
    out: list[dict[str, Any]] = []
    for (raw,) in rows:
        rec = json.loads(raw)
        if rec.get('phase') != 'completion':
            continue
        ans = {
            k: round(v['noul'], 2)
            for k, v in (rec.get('answers') or {}).items()
            if isinstance(v, dict) and isinstance(v.get('noul'), (int, float))
            and k in ('evidence', 'complete', 'incomplete', 'actionable', 'blocked', 'waiting')
        }
        s1 = (rec.get('stage1_jev') or {}).get('answers') or {}
        s1_short = {
            k: round(v['noul'], 2)
            for k, v in s1.items()
            if isinstance(v, dict) and isinstance(v.get('noul'), (int, float))
            and k in ('evidence', 'complete', 'incomplete')
        }
        out.append({
            'revision': rec.get('revision'),
            'decision': rec.get('decision'),
            'reason': rec.get('reason'),
            'coherence': (rec.get('coherence') or {}).get('reason'),
            'delivered': (rec.get('delivery') or {}).get('delivered'),
            'stage1_jev': s1_short or None,
            'answers': ans,
            'unmet_requirements': rec.get('unmet_requirements'),
        })
    return out


def _git_summary(ws: Path) -> dict[str, Any]:
    st = subprocess.run(['git', 'status', '--short'], cwd=ws, capture_output=True, text=True, timeout=15, check=False)
    diff = subprocess.run(['git', 'diff', '--stat'], cwd=ws, capture_output=True, text=True, timeout=15, check=False)
    if st.returncode != 0:
        return {'is_git': False}
    changed = [line for line in st.stdout.splitlines() if line.strip() and line.strip() != '?? .venv']
    return {
        'is_git': True,
        'changed_files': changed[:40],
        'diff_stat': diff.stdout.strip()[-600:],
    }


def _verify_env(ws: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Strip Hermes runtime PYTHONPATH when verifying an external repo with its own .venv."""
    env = dict(os.environ if base_env is None else base_env)
    if (ws / '.venv').exists() and '/.hermes/installs/' in env.get('PYTHONPATH', ''):
        env.pop('PYTHONPATH', None)
        env.pop('VIRTUAL_ENV', None)
    return env


def _estimate_cost_usd(
    *,
    actor_model: str,
    reported_cost: float,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    if actor_model.endswith(':free'):
        return 0.0
    if reported_cost > 0:
        return round(reported_cost, 6)
    return round((prompt_tokens * 0.10 + completion_tokens * 0.50) / 1_000_000, 6)


def _run_verify(ws: Path, cmd: str) -> dict[str, Any] | None:
    if not cmd:
        return None
    try:
        p = subprocess.run(
            shlex.split(cmd),
            cwd=ws,
            env=_verify_env(ws),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        tail = ((p.stdout or '') + '\n' + (p.stderr or '')).strip()[-800:]
        return {'exit_code': p.returncode, 'passed': p.returncode == 0, 'output_tail': tail}
    except subprocess.TimeoutExpired:
        return {'exit_code': -1, 'passed': False, 'output_tail': 'verify_timeout_120s'}


def execute_worker_inprocess(
    *,
    arm_dir: Path,
    workspace: Path,
    task_id: str,
    arm: str,
    turns: list[str],
    actor_model: str,
    judge_model: str,
    auditor_model: str,
    max_iterations: int,
    max_tokens: int,
    verify_cmd: str,
) -> dict[str, Any]:
    from hermes_cli.config import atomic_config_write, load_config
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    home = arm_dir / 'hermes'
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True, exist_ok=True)

    os.environ['HERMES_HOME'] = str(home)
    os.environ['TERMINAL_CWD'] = str(workspace)
    os.environ['TERMINAL_ENV'] = 'local'
    os.environ['HERMES_EXEC_ASK'] = '0'
    os.chdir(workspace)

    cfg = load_config()
    cfg['model'] = {'default': actor_model, 'provider': 'openrouter'}
    ic = arm_config(arm, judge_model)
    if auditor_model and ic.get('provider') == 'cascade':
        ic['auditor_model'] = auditor_model
    elif auditor_model and ic.get('provider') == 'auxiliary':
        ic['model'] = auditor_model
    cfg['agent']['intent_attractor'] = ic
    cfg['terminal'] = {'backend': 'local', 'timeout': 30}
    cfg['approvals'] = {'mode': 'off'}
    cfg['compression'] = {'enabled': False}
    atomic_config_write(home / 'config.yaml', cfg)

    db = open_persistence(profile_scope(home=home))
    sid = f'dogfood-{task_id}-{arm}'

    agent: Any = AIAgent(
        model=actor_model,
        provider='openrouter',
        api_key=os.environ['OPENROUTER_API_KEY'],
        base_url='https://openrouter.ai/api/v1',
        quiet_mode=True,
        session_id=sid,
        persistence=db,
        enabled_toolsets=['file', 'terminal'],
        max_iterations=max_iterations,
        max_tokens=max_tokens,
        skip_context_files=True,
        skip_memory=True,
        skip_background_review=True,
        cwd=str(workspace),
    )
    agent._disable_streaming = True
    agent.compression_enabled = False
    agent.save_trajectories = False

    started = time.monotonic()
    history: list[dict[str, Any]] = []
    api_calls = 0
    any_failed = False
    turn_previews: list[str] = []
    last_res: dict[str, Any] = {}
    for user_msg in turns:
        res = agent.run_conversation(user_msg, conversation_history=history or None)
        last_res = res
        history = res.get('messages') or history
        api_calls += int(res.get('api_calls', 0) or 0)
        any_failed = any_failed or bool(res.get('failed'))
        turn_previews.append((res.get('final_response') or '')[:300])
    wall = round(time.monotonic() - started, 2)
    intent_meta = _collect_intent_meta(db, sid) if arm != 'A' else None

    tool_calls = sum(len(m.get('tool_calls') or []) for m in history if m.get('role') == 'assistant')
    intent_tool_calls = sum(
        1 for m in history if m.get('role') == 'assistant'
        for tc in (m.get('tool_calls') or [])
        if (tc.get('function') or {}).get('name') == 'intent_control'
    )
    prompt_tokens = int(getattr(agent, 'session_prompt_tokens', 0) or 0)
    completion_tokens = int(getattr(agent, 'session_completion_tokens', 0) or 0)
    reported_cost = float(getattr(agent, 'session_estimated_cost_usd', 0.0) or 0.0)
    usd = _estimate_cost_usd(
        actor_model=actor_model,
        reported_cost=reported_cost,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )

    agent.close()
    db.close()

    completions = _collect_completion_details(home / 'state.db') if arm != 'A' else []
    verify = _run_verify(workspace, verify_cmd)
    record = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'task_id': task_id,
        'arm': arm,
        'turns_count': len(turns),
        'actor_model': actor_model,
        'judge_provider': ic.get('provider') if arm != 'A' else None,
        'judge_model': ic.get('model') if arm != 'A' else None,
        'auditor_model': ic.get('auditor_model') if arm != 'A' else None,
        'workspace': str(workspace),
        'state_db': str(home / 'state.db'),
        'failed': any_failed,
        'api_calls': api_calls,
        'action_tool_calls': tool_calls - intent_tool_calls,
        'intent_tool_calls': intent_tool_calls,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'prompt_tokens_per_call': round(prompt_tokens / api_calls) if api_calls else 0,
        'cost_usd': usd,
        'wall_seconds': wall,
        'final_preview': (last_res.get('final_response') or '')[:400],
        'turn_previews': turn_previews,
        'git': _git_summary(workspace),
        'verify': verify,
        'intent': intent_meta,
        'completions': completions,
    }
    (arm_dir / 'summary.json').write_text(json.dumps(record, indent=2, default=str), encoding='utf-8')
    return record


def _prepare_workspace(arm_dir: Path, repo: Path | None, workdir: Path | None, ref: str = 'HEAD') -> Path:
    if repo is not None:
        wt = arm_dir / 'worktree'
        if wt.exists():
            subprocess.run(['git', 'worktree', 'remove', '--force', str(wt)], cwd=repo, capture_output=True, timeout=60, check=False)
            if wt.exists():
                shutil.rmtree(wt)
        p = subprocess.run(
            ['git', 'worktree', 'add', '--detach', str(wt), ref],
            cwd=repo, capture_output=True, text=True, timeout=60, check=False,
        )
        if p.returncode != 0:
            raise RuntimeError(f'git worktree add failed: {p.stderr.strip()}')
        repo_venv = repo / '.venv'
        wt_venv = wt / '.venv'
        if repo_venv.exists() and not wt_venv.exists():
            wt_venv.symlink_to(repo_venv)
        return wt
    if workdir is not None:
        return workdir.resolve()
    ws = arm_dir / 'workspace'
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _spawn_arm(
    *,
    run_dir: Path,
    arm: str,
    repo: Path | None,
    workdir: Path | None,
    ref: str,
    task_id: str,
    turns_file: Path,
    actor_model: str,
    judge_model: str,
    auditor_model: str,
    max_iterations: int,
    max_tokens: int,
    verify_cmd: str,
    timeout_s: int,
) -> dict[str, Any]:
    arm_dir = run_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    ws = _prepare_workspace(arm_dir, repo, workdir, ref=ref)
    cmd = [
        sys.executable, '-m', 'evals.intent_bench.dispatch_worker',
        '--worker',
        '--arm-dir', str(arm_dir),
        '--workspace', str(ws),
        '--task-id', task_id,
        '--arm', arm,
        '--turns-file', str(turns_file),
        '--model', actor_model,
        '--judge-model', judge_model,
        '--auditor-model', auditor_model,
        '--max-iterations', str(max_iterations),
        '--max-tokens', str(max_tokens),
        '--verify-cmd', verify_cmd,
    ]
    repo_root = Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=timeout_s, check=False)
        rc, err = proc.returncode, (proc.stderr or proc.stdout)[-800:]
    except subprocess.TimeoutExpired:
        rc, err = -1, f'worker_timeout_{timeout_s}s'
    summary = arm_dir / 'summary.json'
    if rc == 0 and summary.exists():
        return json.loads(summary.read_text(encoding='utf-8'))
    return {
        'task_id': task_id, 'arm': arm, 'workspace': str(ws), 'failed': True,
        'api_calls': 0, 'action_tool_calls': 0, 'cost_usd': 0.0, 'wall_seconds': float(timeout_s) if rc == -1 else 0.0,
        'worker_error': err,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--arm-dir', default='')
    ap.add_argument('--workspace', default='')
    ap.add_argument('--repo', default='')
    ap.add_argument('--ref', default='HEAD')
    ap.add_argument('--workdir', default='')
    ap.add_argument('--task-id', required=True)
    ap.add_argument('--arm', default='')
    ap.add_argument('--arms', default='D0-cascade')
    ap.add_argument('--prompt', default='')
    ap.add_argument('--prompt-file', default='')
    ap.add_argument('--turn', action='append', default=[])
    ap.add_argument('--turns-file', default='')
    ap.add_argument('--model', default=DEFAULT_ACTOR_MODEL)
    ap.add_argument('--judge-model', default=DEFAULT_JUDGE_MODEL)
    ap.add_argument('--auditor-model', default='thinkingmachines/inkling-2-small')
    ap.add_argument('--max-iterations', type=int, default=20)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--sequential', action='store_true', help='run arms sequentially (avoids :free 429 limits)')
    ap.add_argument('--arm-delay', type=float, default=0.0, help='seconds to sleep between sequential arms')
    ap.add_argument('--verify-cmd', default='')
    ap.add_argument('--timeout', type=int, default=420)
    ap.add_argument('--out', default='')
    ap.add_argument('--ledger', default='/Users/sciphi/.hermes/intent-dogfood/ledger.jsonl')
    args = ap.parse_args(argv)

    if args.turns_file:
        turns = json.loads(Path(args.turns_file).read_text(encoding='utf-8'))
    elif args.turn:
        turns = list(args.turn)
    else:
        prompt = Path(args.prompt_file).read_text(encoding='utf-8') if args.prompt_file else args.prompt
        turns = [prompt]
    if not turns or not all(isinstance(t, str) and t.strip() for t in turns):
        raise SystemExit('Provide at least one non-empty --prompt, --turn, or --turns-file.')

    if args.worker:
        execute_worker_inprocess(
            arm_dir=Path(args.arm_dir), workspace=Path(args.workspace),
            task_id=args.task_id, arm=args.arm, turns=turns,
            actor_model=args.model, judge_model=args.judge_model,
            auditor_model=args.auditor_model, max_iterations=args.max_iterations,
            max_tokens=args.max_tokens, verify_cmd=args.verify_cmd,
        )
        return 0

    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    repo = Path(args.repo).resolve() if args.repo else None
    workdir = Path(args.workdir).resolve() if args.workdir else None
    if len(arms) > 1 and workdir is not None and repo is None:
        raise SystemExit('Paired multi-arm runs require --repo (creates isolated git worktrees per arm).')

    run_dir = Path(args.out or f'/Users/sciphi/.hermes/intent-dogfood/runs/dogfood-{args.task_id}-{int(time.time())}')
    run_dir.mkdir(parents=True, exist_ok=True)
    turns_file = run_dir / 'turns.json'
    turns_file.write_text(json.dumps(turns, indent=2), encoding='utf-8')

    results: list[dict[str, Any]] = []
    if args.sequential or len(arms) <= 1:
        for idx, arm in enumerate(arms):
            if idx > 0 and args.arm_delay > 0:
                time.sleep(args.arm_delay)
            results.append(
                _spawn_arm(
                    run_dir=run_dir, arm=arm, repo=repo, workdir=workdir, ref=args.ref,
                    task_id=args.task_id, turns_file=turns_file, actor_model=args.model,
                    judge_model=args.judge_model, auditor_model=args.auditor_model,
                    max_iterations=args.max_iterations, max_tokens=args.max_tokens,
                    verify_cmd=args.verify_cmd, timeout_s=args.timeout,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=len(arms)) as pool:
            futs = [
                pool.submit(
                    _spawn_arm, run_dir=run_dir, arm=arm, repo=repo, workdir=workdir, ref=args.ref,
                    task_id=args.task_id, turns_file=turns_file, actor_model=args.model,
                    judge_model=args.judge_model, auditor_model=args.auditor_model,
                    max_iterations=args.max_iterations, max_tokens=args.max_tokens,
                    verify_cmd=args.verify_cmd, timeout_s=args.timeout,
                )
                for arm in arms
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

    results.sort(key=lambda r: arms.index(r['arm']))
    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open('a', encoding='utf-8') as fh:
        for r in results:
            fh.write(json.dumps(r, default=str) + '\n')

    (run_dir / 'digest.json').write_text(json.dumps(results, indent=2, default=str), encoding='utf-8')
    for r in results:
        im = r.get('intent') or {}
        ver = r.get('verify')
        v_str = f'verify={ver["passed"]}' if ver else 'verify=n/a'
        files_n = len((r.get('git') or {}).get('changed_files') or [])
        print(
            f'[{r["task_id"]} | {r["arm"]:10s}] model={r.get("actor_model")} failed={r.get("failed")} '
            f'{v_str} files={files_n} api={r.get("api_calls")} tools={r.get("action_tool_calls")} '
            f'rep={im.get("protocol_repairs",0)} cont={im.get("continuations",0)} '
            f'comps={len(r.get("completions") or [])} ${r.get("cost_usd",0):.4f} {r.get("wall_seconds",0):.1f}s '
            f'ws={r.get("workspace")}'
        )
        for c in r.get('completions') or []:
            print(f'   stop-gate r={c["revision"]}: {c["decision"]} ({c["reason"]}) s1={c["stage1_jev"]} ans={c["answers"]} gaps={c["unmet_requirements"]}')
    print(f'RUN_DIR={run_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
