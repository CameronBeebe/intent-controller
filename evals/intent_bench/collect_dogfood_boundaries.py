"""Collect and deduplicate stop boundaries across all state.db files in a dogfood ledger."""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from evals.intent_bench.trace_replay_extract import extract, open_readonly
from evals.intent_bench.trace_replay_eval import PREMATURE, effective_label, next_user_action


def read_ledger(ledger_path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(ledger_path).open(encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dedupe_boundaries(boundaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the final assistant stop before each distinct (session_id, next_user) transition."""
    deduped: list[dict[str, Any]] = []
    last_key: tuple[Any, Any, Any] | None = None
    for b in boundaries:
        nxt = b.get('next_user') or {}
        key = (b.get('session_id'), nxt.get('kind'), nxt.get('message_id'))
        if deduped and key == last_key:
            deduped[-1] = b
        else:
            deduped.append(b)
            last_key = key
    return deduped


def _session_ids_in_db(db_path: Path) -> list[str]:
    con = open_readonly(db_path)
    try:
        return [str(r[0]) for r in con.execute('SELECT id FROM sessions ORDER BY id').fetchall()]
    finally:
        con.close()


def collect_boundaries(
    ledger_path: str | Path,
    *,
    include_task_meta: bool = True,
    scrub_paths: bool = True,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for row in read_ledger(ledger_path):
        raw_db = row.get('state_db')
        if not raw_db:
            continue
        db_path = Path(raw_db)
        if not db_path.exists():
            continue
        sids = _session_ids_in_db(db_path)
        if not sids:
            continue
        recs = extract(db_path, sids, scrub_paths=scrub_paths)
        if include_task_meta:
            for rec in recs:
                rec['dogfood_task_id'] = row.get('task_id')
                rec['dogfood_arm'] = row.get('arm')
                rec['dogfood_model'] = row.get('actor_model')
        collected.extend(recs)
    return dedupe_boundaries(collected)


def write_boundaries(boundaries: list[dict[str, Any]], out_path: str | Path) -> None:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8') as fh:
        for b in boundaries:
            fh.write(json.dumps(b, ensure_ascii=False) + '\n')


def group_key(record: dict[str, Any]) -> Any:
    """Leak-free grouping unit: the dogfood task, falling back to the session."""
    key = record.get('dogfood_task_id') or record.get('session_id')
    if key is None:
        raise ValueError('boundary record has neither dogfood_task_id nor session_id')
    return key


def missing_task_id_count(records: list[dict[str, Any]]) -> int:
    """Boundaries without a primary ``dogfood_task_id``; grouping would fall back to sessions."""
    return sum(1 for rec in records if not rec.get('dogfood_task_id'))


def proxy_label(record: dict[str, Any]) -> str:
    """Stratification label; boundaries no proxy rule fires for fall into one stratum."""
    label = next_user_action(record)
    return label if label is not None else 'UNLABELED'


def stratum_label(record: dict[str, Any], label_source: str = 'proxy') -> str:
    """Stratification label from ``proxy``, ``silver``, or ``human`` (never mixed)."""
    label = effective_label(record, label_source)
    return label if label is not None else 'UNLABELED'


def _group_records(records: list[dict[str, Any]]) -> dict[Any, list[dict[str, Any]]]:
    groups: dict[Any, list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(group_key(rec), []).append(rec)
    return groups


def _split_cost(cur: dict[str, int], group_counts: dict[str, int], target: dict[str, float]) -> float:
    """Marginal chi-squared error delta from placing ``group_counts`` into a split."""
    cost = 0.0
    for label, count in group_counts.items():
        before = cur.get(label, 0)
        after = before + count
        want = max(target.get(label, 0.0), 0.5)
        cost += ((after - want) ** 2 - (before - want) ** 2) / want
    return cost


def stratified_split(
    records: list[dict[str, Any]],
    *,
    train: float = 0.8,
    dev: float = 0.1,
    test: float = 0.1,
    seed: int = 42,
    label_source: str = 'proxy',
    require_premature_coverage: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Leak-free stratified train/dev/test split.

    Whole tasks (``dogfood_task_id``, falling back to ``session_id``) are assigned
    to exactly one split, so no task's boundaries ever straddle train/dev/test.
    Groups are placed greedily so each split's label record counts land near
    the requested proportions; ``seed`` drives the group shuffle. The opt-in
    coverage constraint preserves one PREMATURE_STOP-positive task per active
    split when there are enough distinct positive tasks. It never splits a task.
    """
    splits = ('train', 'dev', 'test')
    raw = {'train': float(train), 'dev': float(dev), 'test': float(test)}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError('split proportions must sum to a positive number')
    fracs = {name: raw[name] / total for name in splits}
    empty = {name: [] for name in splits}
    if not records:
        return empty

    groups = _group_records(records)
    labels = [stratum_label(rec, label_source) for rec in records]
    label_of = {id(rec): lbl for rec, lbl in zip(records, labels)}
    label_totals: dict[str, int] = {}
    for lbl in labels:
        label_totals[lbl] = label_totals.get(lbl, 0) + 1
    target = {name: {label: fracs[name] * count for label, count in label_totals.items()}
              for name in splits}

    order = list(groups.items())
    random.Random(seed).shuffle(order)
    # Place groups carrying rarer labels first so small splits receive rare-class seats.
    order.sort(
        key=lambda item: min((label_totals.get(label_of[id(r)], 10**9) for r in item[1]), default=10**9)
    )
    group_histograms = {
        key: dict(Counter(label_of[id(rec)] for rec in group_records))
        for key, group_records in order
    }
    active = tuple(name for name in splits if fracs[name] > 0) if require_premature_coverage else splits
    positive_remaining = sum(PREMATURE in hist for hist in group_histograms.values())
    uncovered = set(active) if require_premature_coverage and positive_remaining >= len(active) else set()
    counts = {name: {} for name in splits}
    assigned: dict[Any, str] = {}
    for key, group_counts in group_histograms.items():
        positive = PREMATURE in group_counts
        positive_remaining -= int(positive)
        # Do not spend one of the last positive tasks on an already covered
        # split. This keeps at least one remaining positive per uncovered split.
        candidates = tuple(name for name in active if name in uncovered) if (
            positive and positive_remaining < len(uncovered)
        ) else active
        best = candidates[0]
        best_cost: float | None = None
        for name in candidates:
            cost = _split_cost(counts[name], group_counts, target[name])
            if best_cost is None or cost < best_cost:
                best, best_cost = name, cost
        for label, count in group_counts.items():
            counts[best][label] = counts[best].get(label, 0) + count
        assigned[key] = best
        if positive:
            uncovered.discard(best)

    out = {name: [] for name in splits}
    for rec in records:
        out[assigned[group_key(rec)]].append(rec)
    return out


def write_splits(splits: dict[str, list[dict[str, Any]]], out_dir: str | Path) -> None:
    """Write train.jsonl/dev.jsonl/test.jsonl; every split file is created."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name in ('train', 'dev', 'test'):
        write_boundaries(splits.get(name, []), target / f'{name}.jsonl')


def split_summary(splits: dict[str, list[dict[str, Any]]], *, label_source: str = 'proxy') -> dict[str, Any]:
    """Per-split counts, label histograms and task seats for the split report."""
    summary: dict[str, Any] = {'total': 0, 'counts': {}, 'by_label': {}, 'tasks_per_split': {},
                               'tasks_by_label': {}, 'label_source': label_source}
    for name in ('train', 'dev', 'test'):
        chunk = splits.get(name, [])
        label_counts: dict[str, int] = {}
        tasks_by_label: dict[str, set[Any]] = {}
        for rec in chunk:
            lbl = stratum_label(rec, label_source)
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
            tasks_by_label.setdefault(lbl, set()).add(group_key(rec))
        summary['counts'][name] = len(chunk)
        summary['by_label'][name] = dict(sorted(label_counts.items()))
        summary['tasks_by_label'][name] = {lbl: len(keys) for lbl, keys in sorted(tasks_by_label.items())}
        summary['tasks_per_split'][name] = len({group_key(rec) for rec in chunk})
        summary['total'] += len(chunk)
    summary['warnings'] = []
    return summary


def split_warnings(summary: dict[str, Any], total: int, min_total: int) -> list[str]:
    """Unbalanced-split warnings: too little data, or a split with no PREMATURE_STOP seat."""
    warnings: list[str] = []
    if total < min_total:
        warnings.append(f'total boundaries {total} below --min-total {min_total}')
    for name in ('train', 'dev', 'test'):
        if summary['by_label'][name].get(PREMATURE, 0) == 0:
            warnings.append(f'{name} split has 0 {PREMATURE} boundaries')
    return warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ledger', default='/Users/sciphi/.hermes/intent-dogfood/ledger.jsonl')
    ap.add_argument('--out', default='/Users/sciphi/.hermes/intent-dogfood/boundaries.jsonl')
    ap.add_argument('--no-task-meta', action='store_true', help='omit dogfood_task_id/arm/model metadata')
    ap.add_argument('--no-scrub-paths', action='store_true', help='skip workspace/home path scrubbing')
    ap.add_argument('--split-out', help='write leak-free stratified train/dev/test JSONL splits into DIR')
    ap.add_argument('--boundaries-in', help='split an existing boundaries JSONL instead of re-collecting from --ledger')
    ap.add_argument('--label-source', choices=('proxy', 'silver', 'human'), default='proxy',
                    help='label source for stratified splitting (default: proxy)')
    ap.add_argument('--require-premature-coverage', action='store_true',
                    help='for a new split, require a distinct PREMATURE_STOP task in each split when feasible')
    ap.add_argument('--seed', type=int, default=42, help='split RNG seed (default 42)')
    ap.add_argument('--min-total', type=int, default=50,
                    help='warn when fewer than this many boundaries are collected (default 50)')
    ap.add_argument('--strict', action='store_true',
                    help='exit with code 2 when any split warning fires')
    args = ap.parse_args(argv)
    # Task-coverage mode claims task-level independence, so refuse inputs whose
    # grouping would silently fall back to session IDs, before writing anything.
    if args.require_premature_coverage and args.no_task_meta and not args.boundaries_in:
        print('error: --require-premature-coverage needs dogfood_task_id; do not combine it with --no-task-meta',
              file=sys.stderr)
        return 2
    if args.boundaries_in:
        with Path(args.boundaries_in).open(encoding='utf-8') as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
    else:
        recs = collect_boundaries(
            args.ledger,
            include_task_meta=not args.no_task_meta,
            scrub_paths=not args.no_scrub_paths,
        )
    if args.require_premature_coverage:
        missing = missing_task_id_count(recs)
        if missing:
            print(f'error: --require-premature-coverage needs a dogfood_task_id on every boundary; '
                  f'{missing} of {len(recs)} boundaries lack one (grouping would fall back to session_id)',
                  file=sys.stderr)
            return 2
    if not args.boundaries_in:
        write_boundaries(recs, args.out)
    if args.split_out:
        splits = stratified_split(
            recs, seed=args.seed, label_source=args.label_source,
            require_premature_coverage=args.require_premature_coverage,
        )
        write_splits(splits, args.split_out)
        summary = split_summary(splits, label_source=args.label_source)
        summary['warnings'] = split_warnings(summary, len(recs), args.min_total)
        summary['require_premature_coverage'] = args.require_premature_coverage
        if args.require_premature_coverage:
            count = sum(hist.get(PREMATURE, 0) for hist in summary['tasks_by_label'].values())
            if count < len(splits):
                summary['warnings'].append(
                    f'{PREMATURE} task coverage infeasible: {count} distinct positive tasks for {len(splits)} splits'
                )
        split_dir = Path(args.split_out)
        (split_dir / 'split_summary.json').write_text(
            json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        for warning in summary['warnings']:
            print(f'warning: {warning}', file=sys.stderr)
        sizes = {name: len(splits[name]) for name in ('train', 'dev', 'test')}
        print(f'Split {len(recs)} boundaries -> {args.split_out} ' + json.dumps(sizes, sort_keys=True))
        if args.strict and summary['warnings']:
            return 2
    print(f'Collected {len(recs)} deduplicated boundaries -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
