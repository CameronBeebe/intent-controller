"""Collect and deduplicate stop boundaries across all state.db files in a dogfood ledger."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evals.intent_bench.trace_replay_extract import extract, open_readonly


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ledger', default='/Users/sciphi/.hermes/intent-dogfood/ledger.jsonl')
    ap.add_argument('--out', default='/Users/sciphi/.hermes/intent-dogfood/boundaries.jsonl')
    ap.add_argument('--no-task-meta', action='store_true', help='omit dogfood_task_id/arm/model metadata')
    ap.add_argument('--no-scrub-paths', action='store_true', help='skip workspace/home path scrubbing')
    args = ap.parse_args(argv)
    recs = collect_boundaries(
        args.ledger,
        include_task_meta=not args.no_task_meta,
        scrub_paths=not args.no_scrub_paths,
    )
    write_boundaries(recs, args.out)
    print(f'Collected {len(recs)} deduplicated boundaries -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
