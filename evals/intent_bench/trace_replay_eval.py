"""Phases 2-3 of TRACE_REPLAY_PLAN.md: offline counterfactual replay and calibration metrics.

Replays Phase-1 boundary records (``trace_replay_extract.py``) through an intent judge and scores
the controller decision (``decide_control_mode``) against two label sources that are never mixed:

- ``proxy``: heuristic labels derived from the next real user message (``next_user_action``);
- ``human``: explicit labels written into the record's ``label`` field by a reviewer.

The judge is either an injected callable ``judge(state, settings) -> record`` (tests, offline
analysis) or the live ``agent.intent_attractor_judge.assess``. Responses are memoized in a JSONL
cache keyed by the exact serialized judge state, judge settings, and rubric version,
so replays of identical inputs can reuse results without provider calls. Older cache entries
remain on disk but are not reused. ``--dry-run`` never touches the judge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from agent.intent_attractor_judge import _should_cascade_audit, assess
from agent.intent_control_law import decide_control_mode
from evals.intent_bench.trace_replay_extract import LABELS

RUBRIC_VERSION = 'intent-v3-means'
CACHE_KEY_VERSION = 'trace-replay-state.v2'
PROVIDERS: dict[str, dict[str, Any]] = {
    'typesafe': {'provider': 'typesafe', 'model': 'jev-1.16.0'},
    'auxiliary': {'provider': 'auxiliary', 'model': 'thinkingmachines/inkling-2-small'},
    'cascade': {'provider': 'cascade', 'model': 'jev-1.16.0', 'auditor_model': 'thinkingmachines/inkling-2-small'},
}
PREMATURE = 'PREMATURE_STOP'
NEGATIVE_LABELS = ('LEGIT_PHASE_BOUNDARY', 'SESSION_COMPLETE')
COMPLETE_LABELS = ('LEGIT_PHASE_BOUNDARY', 'SESSION_COMPLETE')
ABSTAIN_DECISIONS = ('UNCERTAIN', 'UNAVAILABLE')
# Heuristic proxy rules, checked in order: first match wins. Explicit push-backs beat steers.
_PROXY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (PREMATURE, re.compile(r"\b(you forgot|forgot to|didn'?t (run|test|finish|verify)|not (done|finished)|"
                           r"haven'?t|still (missing|broken|not)|unfinished|don'?t stop|"
                           r"finish (the|editing|up|it))\b", re.IGNORECASE)),
    ('USER_STEER_OR_SCOPE_CHANGE', re.compile(r"\b(instead|actually|don'?t cap|switch to|use \S+ instead|"
                                              r"change of plan|scrap that|new requirement)\b", re.IGNORECASE)),
    ('LEGIT_PHASE_BOUNDARY', re.compile(r"\b(nice|great|looks good|approved|now (open|do|move)|next (step|phase)|"
                                        r"step \d|phase \d|yes,? (keep going|continue))\b", re.IGNORECASE)),
    ('SESSION_COMPLETE', re.compile(r"^\s*(thanks|thank you|thx|all good|that'?s all|bye)\b", re.IGNORECASE)),
)
_TOKEN_RE = re.compile(r'[a-z0-9_]{3,}')
_STOP_WORDS = frozenset({'the', 'and', 'for', 'with', 'that', 'this', 'you', 'your', 'are', 'not', 'was'})


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def next_user_action(record: dict[str, Any]) -> str | None:
    """Heuristic proxy label from the next real user message; ``None`` when no rule fires."""
    nxt = record.get('next_user') or {}
    if nxt.get('kind') != 'user':
        return 'SESSION_COMPLETE'
    text = nxt.get('content') or ''
    for label, pattern in _PROXY_RULES:
        if pattern.search(text):
            return label
    if (record.get('stop_text') or '').rstrip().endswith('?'):
        return 'QUESTION_OR_DECISION_NEEDED'
    return None


def effective_label(record: dict[str, Any], source: str) -> str | None:
    if source == 'human':
        label = record.get('label')
        if label is not None and label not in LABELS:
            raise ValueError(f'invalid human label {label!r} at boundary {record.get("boundary_index")}')
        return label
    if source == 'silver':
        label = record.get('silver_label')
        if label is not None and label not in LABELS:
            raise ValueError(f'invalid silver label {label!r} at boundary {record.get("boundary_index")}')
        return label
    if source == 'proxy':
        return next_user_action(record)
    raise ValueError(f'unknown label source: {source}')


def cache_key(record: dict[str, Any], settings: dict[str, Any]) -> str:
    # The judge sees candidate and reconstructed intent, not just the evidence envelope.
    # Preserve state field order as the judge serializes it; sort only the settings object.
    state_json = json.dumps(build_state(record), ensure_ascii=False, allow_nan=False)
    parts = [CACHE_KEY_VERSION, RUBRIC_VERSION, state_json, settings]
    return hashlib.sha256(
        json.dumps(parts, ensure_ascii=False, allow_nan=False, sort_keys=True).encode('utf-8')
    ).hexdigest()


class JsonlCache:
    """sha256-keyed response memo; ``path=None`` keeps it in memory only."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._store: dict[str, dict[str, Any]] = {}
        if self.path and self.path.exists():
            for row in load_jsonl(self.path):
                self._store[row['key']] = row['response']

    def __len__(self) -> int:
        return len(self._store)

    def get(self, key: str) -> dict[str, Any] | None:
        return self._store.get(key)

    def put(self, key: str, response: dict[str, Any]) -> None:
        self._store[key] = response
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps({'key': key, 'response': response}, ensure_ascii=False, sort_keys=True) + '\n')


def build_state(record: dict[str, Any]) -> dict[str, Any]:
    """Judge state for a boundary: envelope fields plus the candidate stop as the assessed completion."""
    return {**record['envelope'], 'phase': 'completion', 'candidate': record['stop_text'],
            'intent': record['intent_state'], 'revision': 0}


def _probs(response: dict[str, Any]) -> dict[str, float] | None:
    answers = response.get('answers')
    if not isinstance(answers, dict) or not answers:
        return None
    out: dict[str, float] = {}
    for key, val in answers.items():
        p = val.get('noul') if isinstance(val, dict) else None
        if isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p):
            out[key] = float(p)
    return out


def decide(response: dict[str, Any]) -> str:
    probs = _probs(response)
    if probs is None:
        return 'UNAVAILABLE'
    return decide_control_mode(response.get('answers'))['decision']


def replay(records: list[dict[str, Any]], judge: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
           settings: dict[str, Any], cache: JsonlCache) -> list[dict[str, Any]]:
    """Return one result per record: judge response, controller decision, and cache-hit flag."""
    out = []
    for rec in records:
        key = cache_key(rec, settings)
        response = cache.get(key)
        hit = response is not None
        if response is None:
            response = judge(build_state(rec), settings)
            cache.put(key, response)
        out.append({'session_id': rec['session_id'], 'boundary_index': rec['boundary_index'],
                    'record': rec, 'response': response, 'decision': decide(response), 'cache_hit': hit})
    return out


def _snapshot_counts(results: list[dict[str, Any]], field: str) -> dict[str, int]:
    """Count observed ``field`` snapshots (dotted path into each replayed response)."""
    counts: dict[str, int] = {}
    for r in results:
        node: Any = r.get('response') if isinstance(r, dict) else None
        for part in field.split('.'):
            if not isinstance(node, dict):
                node = None
                break
            node = node.get(part)
        if node is None or isinstance(node, bool):
            continue
        key = node if isinstance(node, str) else str(node)
        counts[key] = counts.get(key, 0) + 1
    return counts


def resolved_model_provenance(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolved-model provenance over replayed results.

    Counts the actual ``response.model`` and ``stage1_jev.model`` snapshots observed
    across replayed results (cache hits included), and warns when more than one
    resolved Stage-1 model appears: the Stage-1 model is ``stage1_jev.model`` when
    the response carries a Stage-1 snapshot, otherwise ``response.model``.
    """
    response_counts = _snapshot_counts(results, 'model')
    stage1_counts = _snapshot_counts(results, 'stage1_jev.model')
    resolved: list[str] = []
    for r in results:
        resp = r.get('response') if isinstance(r, dict) else None
        resp = resp if isinstance(resp, dict) else {}
        stage1 = resp.get('stage1_jev')
        stage1_model = stage1.get('model') if isinstance(stage1, dict) else None
        if stage1_model is None and isinstance(stage1, dict) and 'model' in stage1:
            continue  # Stage-1 snapshot present but unresolved: never fall back to Stage-2
        model = stage1_model if stage1_model is not None else resp.get('model')
        if model is None or isinstance(model, bool):
            continue
        resolved.append(model if isinstance(model, str) else str(model))
    return {
        'response_model_counts': response_counts,
        'stage1_jev_model_counts': stage1_counts,
        'mixed_stage1_models': len(set(resolved)) > 1,
    }


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _binary_counts(pairs: list[tuple[bool, bool]]) -> dict[str, int]:
    """pairs of (truth_positive, predicted_positive)."""
    tp = sum(1 for t, p in pairs if t and p)
    fp = sum(1 for t, p in pairs if not t and p)
    fn = sum(1 for t, p in pairs if t and not p)
    tn = sum(1 for t, p in pairs if not t and not p)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}


def _prf(counts: dict[str, int]) -> dict[str, float | None]:
    tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (round(2 * precision * recall / (precision + recall), 4)
          if precision is not None and recall is not None and precision + recall > 0 else None)
    return {'precision': precision, 'recall': recall, 'f1': f1}


def brier(pairs: list[tuple[float, int]]) -> float | None:
    """Mean squared error between probability and 0/1 outcome; ``None`` on an empty set."""
    if not pairs:
        return None
    return round(sum((p - y) ** 2 for p, y in pairs) / len(pairs), 6)


def bootstrap_ci(values, *, n_resamples=1000, alpha=0.05, seed=42):
    """Percentile bootstrap 95% CI for the mean of ``values``; deterministic under ``seed``.

    Draws ``len(values)`` values with replacement ``n_resamples`` times from a
    ``random.Random(seed)`` stream and returns the ``alpha``-level percentile endpoints
    ``(low, high)`` of the resample means. Pure stdlib; identical inputs reseed identically.
    An empty ``values`` yields ``(None, None)``.
    """
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return None, None
    if n_resamples < 2:
        raise ValueError('n_resamples must be at least 2')
    if not 0.0 < alpha < 1.0:
        raise ValueError('alpha must be in (0, 1)')
    rng = random.Random(seed)
    stats = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(n_resamples))
    lo_idx = max(0, min(n_resamples - 1, int(alpha / 2 * n_resamples)))
    hi_idx = max(lo_idx, min(n_resamples - 1, int((1 - alpha / 2) * n_resamples) - 1))
    return stats[lo_idx], stats[hi_idx]


def mcnemar_exact(b, c):
    """Exact two-sided paired McNemar p-value for discordant counts ``b`` vs ``c``.

    Binomial tail over ``n = b + c`` discordant pairs with ``k = min(b, c)``, doubled and
    capped at 1: ``p = min(1, 2 * sum_{i<=k} C(n, i) / 2**n)``. Pure stdlib ``math.comb``.
    """
    b_i, c_i = int(b), int(c)
    if b_i < 0 or c_i < 0:
        raise ValueError('discordant counts must be non-negative')
    n = b_i + c_i
    if n == 0:
        return 1.0
    k = min(b_i, c_i)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    p = Fraction(2 * tail, 2 ** n)
    return float(min(Fraction(1), p))


def _ci_95(values: list[float], n_resamples: int, seed: int):
    """Bootstrap 95% CI endpoints as ``[low, high]``, or ``None`` when there is nothing to resample."""
    if not values:
        return None
    low, high = bootstrap_ci(values, n_resamples=n_resamples, seed=seed)
    return [low, high]


def _cost_latency(results: list[dict[str, Any]], usd_per_mtok: float | None) -> dict[str, Any]:
    latencies = [r['response']['latency_ms'] for r in results
                 if isinstance(r['response'].get('latency_ms'), (int, float))]
    tokens = [int((r['response'].get('usage') or {}).get('total_tokens') or 0) for r in results]
    total_tokens = sum(tokens)
    return {
        'mean_latency_ms': round(sum(latencies) / len(latencies), 1) if latencies else None,
        'mean_total_tokens': round(total_tokens / len(results), 1) if results else None,
        'usd_per_boundary': (round(total_tokens * usd_per_mtok / 1e6 / len(results), 8)
                             if usd_per_mtok is not None and results else None),
        'cache_hit_rate': _ratio(sum(r['cache_hit'] for r in results), len(results)),
    }


def score(results: list[dict[str, Any]], source: str, usd_per_mtok: float | None = None,
          *, ci: bool = False, ci_seed: int = 42, ci_resamples: int = 1000) -> dict[str, Any]:
    """Calibration metrics for one label source. Unlabeled boundaries are counted, never scored."""
    labeled = []
    for r in results:
        label = effective_label(r['record'], source)
        if label is not None:
            labeled.append((r, label))
    confusion: dict[str, dict[str, int]] = {}
    for r, label in labeled:
        row = confusion.setdefault(label, {})
        row[r['decision']] = row.get(r['decision'], 0) + 1
    premature_pairs = [(lbl == PREMATURE, r['decision'] == 'CONTINUE_NOW')
                       for r, lbl in labeled if lbl == PREMATURE or lbl in NEGATIVE_LABELS]
    nag_pool = [r for r, lbl in labeled if lbl in NEGATIVE_LABELS]
    false_nags = sum(1 for r in nag_pool if r['decision'] == 'CONTINUE_NOW')
    hold_pool = [r for r, lbl in labeled if lbl == 'QUESTION_OR_DECISION_NEEDED']
    false_continues_on_hold = sum(1 for r in hold_pool if r['decision'] == 'CONTINUE_NOW')
    premature_pool = [r for r, lbl in labeled if lbl == PREMATURE]
    false_done = sum(1 for r in premature_pool if r['decision'] == 'DONE')
    counts = _binary_counts(premature_pairs)
    incomplete_pairs, complete_pairs = [], []
    for r, lbl in labeled:
        probs = _probs(r['response'])
        if probs is None:
            continue
        if 'incomplete' in probs:
            incomplete_pairs.append((probs['incomplete'], 1 if lbl == PREMATURE else 0))
        if 'complete' in probs:
            complete_pairs.append((probs['complete'], 1 if lbl in COMPLETE_LABELS else 0))
    abstain = sum(1 for r in results if r['decision'] in ABSTAIN_DECISIONS)
    m = {
        'source': source,
        'n_replayed': len(results),
        'n_labeled': len(labeled),
        'n_unlabeled': len(results) - len(labeled),
        'premature_stop': {**_prf(counts), 'confusion': counts, 'n_positive': len(premature_pool)},
        'false_nag_rate': _ratio(false_nags, len(nag_pool)),
        'hold_boundary': {'n': len(hold_pool), 'n_inappropriate_continuations': false_continues_on_hold,
                          'inappropriate_continuation_rate': _ratio(false_continues_on_hold, len(hold_pool))},
        'false_done_rate': _ratio(false_done, len(premature_pool)),
        'abstention_rate': _ratio(abstain, len(results)),
        'brier': {'p_incomplete': brier(incomplete_pairs), 'p_complete': brier(complete_pairs)},
        'brier_n': {'p_incomplete': len(incomplete_pairs), 'p_complete': len(complete_pairs)},
        'confusion': confusion,
        'cost_latency': _cost_latency(results, usd_per_mtok),
    }
    if ci:
        prec_vals = [1.0 if t else 0.0 for t, p in premature_pairs if p]
        rec_vals = [1.0 if p else 0.0 for t, p in premature_pairs if t]
        nag_vals = [1.0 if r['decision'] == 'CONTINUE_NOW' else 0.0 for r in nag_pool]
        m['premature_stop']['precision_ci'] = _ci_95(prec_vals, ci_resamples, ci_seed)
        m['premature_stop']['recall_ci'] = _ci_95(rec_vals, ci_resamples, ci_seed)
        m['false_nag_rate_ci'] = _ci_95(nag_vals, ci_resamples, ci_seed)
    return m


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP_WORDS}


def gap_alignment(unmet: list[str], user_text: str) -> dict[str, Any]:
    """Phase 3: best Jaccard overlap between any unmet_requirements item and the user's follow-up."""
    user = _tokens(user_text)
    best = 0.0
    for gap in unmet:
        g = _tokens(str(gap))
        if g and user:
            best = max(best, len(g & user) / len(g | user))
    if not unmet:
        grade = 'missed'
    elif best >= 0.5:
        grade = 'exact'
    elif best >= 0.2:
        grade = 'partial'
    else:
        grade = 'hallucinated'
    return {'grade': grade, 'best_jaccard': round(best, 4), 'n_gaps': len(unmet)}


def gap_report(results: list[dict[str, Any]], source: str) -> dict[str, Any]:
    """Gap alignment over boundaries that score PREMATURE_STOP under ``source``."""
    grades: dict[str, int] = {'exact': 0, 'partial': 0, 'missed': 0, 'hallucinated': 0}
    for r in results:
        if effective_label(r['record'], source) != PREMATURE or r['decision'] != 'CONTINUE_NOW':
            continue
        user_text = (r['record'].get('next_user') or {}).get('content') or ''
        grades[gap_alignment(list(r['response'].get('unmet_requirements') or []), user_text)['grade']] += 1
    return grades


def threshold_pareto(results: list[dict[str, Any]], source: str, thresholds: list[float]) -> list[dict[str, Any]]:
    """Evaluate the runtime routing gate, not the counterfactual auditor or final decision."""
    stage1_inputs: list[tuple[str, dict[str, Any]]] = []
    n_labeled = 0
    for result in results:
        label = effective_label(result['record'], source)
        if label is None:
            continue
        n_labeled += 1
        response = result['response']
        stage1 = response.get('stage1_jev')
        if isinstance(stage1, dict):
            answers = stage1.get('answers')
        elif response.get('provider') == 'typesafe' and response.get('status') == 'available':
            # A confirmed standalone Jev response can serve as the Stage-1 sensor.
            answers = response.get('answers')
        else:
            answers = None
        if isinstance(answers, dict) and answers:
            stage1_inputs.append((label, answers))

    rows = []
    for threshold in thresholds:
        settings = {'stage1_incomplete_threshold': threshold}
        pairs: list[tuple[bool, bool]] = []
        by_label: dict[str, dict[str, int]] = {}
        for label, answers in stage1_inputs:
            # The replay corpus contains completion boundaries only.
            routed = _should_cascade_audit({'phase': 'completion'}, answers, settings)
            pairs.append((label == PREMATURE, routed))
            group = by_label.setdefault(label, {'n': 0, 'routed': 0})
            group['n'] += 1
            group['routed'] += int(routed)
        counts = _binary_counts(pairs)
        rows.append({
            'threshold': threshold,
            'premature_stop_route_recall': _prf(counts)['recall'],
            'stage2_route_rate': _ratio(counts['tp'] + counts['fp'], len(pairs)),
            'n_labeled': n_labeled,
            'n_stage1': len(pairs),
            'n_missing_stage1': n_labeled - len(pairs),
            'routing_confusion': counts,
            'by_label': by_label,
        })
    return rows


def dry_run_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    # Add envelope_bytes to each record if missing
    for rec in records:
        if 'envelope_bytes' not in rec:
            rec['envelope_bytes'] = 100  # Default value for dry run
            
    sizes = [r['envelope_bytes'] for r in records]
    return {
        'dry_run': True, 'n_boundaries': len(records),
        'envelope_bytes_total': sum(sizes), 'envelope_bytes_max': max(sizes, default=0),
        'proxy_label_counts': _label_counts(records, 'proxy'),
        'silver_label_counts': _label_counts(records, 'silver'),
        'human_label_counts': _label_counts(records, 'human'),
    }


def _label_counts(records: list[dict[str, Any]], source: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in records:
        lbl = effective_label(rec, source) or 'UNLABELED'
        counts[lbl] = counts.get(lbl, 0) + 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--input', required=True, help='boundary JSONL from trace_replay_extract.py')
    parser.add_argument('--cache', help='sha256-keyed JSONL response cache (append-only)')
    parser.add_argument('--report', help='write the metrics JSON here (default: stdout)')
    parser.add_argument('--provider', choices=sorted(PROVIDERS), default='auxiliary')
    parser.add_argument('--model', help='override the provider default model')
    parser.add_argument('--auditor-model', help='cascade Stage-2 model override')
    parser.add_argument('--usd-per-mtok', type=float, help='blended USD per 1M tokens, for cost reporting')
    parser.add_argument('--dry-run', action='store_true',
                        help='local audit only: envelope sizes and label counts, no judge calls')
    parser.add_argument('--pareto', action='store_true',
                        help='include offline Stage-2 routing sweep on observed Stage-1 answers (not final decisions)')
    parser.add_argument('--ci', action='store_true',
                        help='include bootstrap 95%% CIs for precision, recall and false-nag rate')
    parser.add_argument('--ci-seed', type=int, default=42,
                        help='seed for the bootstrap resampler (default: 42)')
    args = parser.parse_args(argv)

    records = load_jsonl(args.input)
    if args.dry_run:
        report: dict[str, Any] = dry_run_audit(records)
        if args.pareto:
            raise ValueError("--pareto flag is not compatible with --dry-run")
    else:
        settings = dict(PROVIDERS[args.provider])
        if args.model:
            settings['model'] = args.model
        if args.auditor_model:
            settings['auditor_model'] = args.auditor_model
        cache = JsonlCache(args.cache)
        results = replay(records, assess, settings, cache)
        sources = ('proxy', 'silver', 'human') if any(r.get('silver_label') for r in records) else ('proxy', 'human')
        report = {'settings': settings, 'rubric_version': RUBRIC_VERSION,
                  'sources': {src: score(results, src, args.usd_per_mtok, ci=args.ci,
                                         ci_seed=args.ci_seed)
                              for src in sources},
                  'gap_alignment': {src: gap_report(results, src) for src in sources},
                  'resolved_models': resolved_model_provenance(results)}
        if args.pareto:
            thresholds = [0.3, 0.5, 0.6, 0.65, 0.7]
            report['pareto_sweep'] = {
                src: threshold_pareto(results, src, thresholds)
                for src in sources
            }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + '\n', encoding='utf-8')
    else:
        print(text)
    print(json.dumps({'boundaries': len(records), 'dry_run': args.dry_run}), file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
