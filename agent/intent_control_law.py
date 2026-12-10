"""Discrete-time closed-loop control law for the intent harness.

Separates:
  - Setpoint / Reference (r_k): revision-fenced intent specification + authority
  - Sensor validation: evidential gating + logical coherence checks over typed
    propositions, plus exact Frechet-Hoeffding bounds on joint fidelity
  - Dynamics: categorical error vector e_k, progress derivative Delta_k in {-1, 0, +1},
    stagnation integral I_k in [0, I_max] with anti-windup, and oscillation detection
  - Progressive structured evidence budgeting (preserves JSON schema under byte caps)
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

DEFAULT_THRESHOLDS = {'high': 0.8, 'low': 0.2}
COMPLEMENT_CONTRADICTION_EPS = 0.35
CONTINUE_MAX_CONFLICT = 0.5
CONTINUE_DOMINANCE_MARGIN = 0.4
CONTINUE_STRONG_INCOMPLETE_ACTIONABLE = 0.7
CONTINUE_ACTIONABLE_MARGIN = 0.25
STAGNATION_MAX = 5
DEFAULT_STAGNATION_THRESHOLD = 3

_FIDELITY_KEYS = ('coverage', 'consistent', 'unsupported')
_EXECUTION_KEYS = ('evidence', 'complete', 'incomplete', 'actionable', 'blocked', 'waiting')


def _finite_prob(answers: dict[str, Any], key: str) -> float | None:
    entry = answers.get(key)
    value = entry.get('noul') if isinstance(entry, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval) and 0.0 <= fval <= 1.0:
            return fval
    return None


def fidelity_bounds(answers: dict[str, Any] | None) -> dict[str, Any]:
    """Exact Frechet-Hoeffding interval and conditional-independence joint fidelity.

    For F = coverage AND consistent AND (not unsupported):
      frechet_lower = max(0, c + k + (1 - u) - 2) <= P(F) <= min(c, k, 1 - u) = frechet_upper
      joint         = c * k * (1 - u) in [frechet_lower, frechet_upper]
    """
    if not isinstance(answers, dict):
        return {'valid': False, 'joint': None, 'frechet_lower': None,
                'frechet_upper': None, 'probabilities': {}}
    probs = {k: _finite_prob(answers, k) for k in _FIDELITY_KEYS}
    present = {k: v for k, v in probs.items() if v is not None}
    if len(present) != len(_FIDELITY_KEYS):
        return {'valid': False, 'joint': None, 'frechet_lower': None,
                'frechet_upper': None, 'probabilities': present}
    c, k, not_u = present['coverage'], present['consistent'], 1.0 - present['unsupported']
    lower = max(0.0, c + k + not_u - 2.0)
    upper = min(c, k, not_u)
    joint = max(lower, min(upper, c * k * not_u))
    return {'valid': True, 'joint': round(joint, 6), 'frechet_lower': round(lower, 6),
            'frechet_upper': round(upper, 6), 'probabilities': present}


def decide_control_mode(answers: dict[str, Any] | None,
                        thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """Evidence-gated, coherence-checked discrete control mode selection.

    Fixes:
      1. Uniform evidential gating: WAIT_FOR_EVENT and BLOCKED require evidence >= hi.
      2. Complementary contradiction detection: complete + incomplete > 1 + eps -> UNCERTAIN.
      3. Mutually exclusive mode conflict detection: multiple simultaneous active modes
         (e.g. WAIT_FOR_EVENT and DONE, or WAIT_FOR_EVENT and BLOCKED) -> UNCERTAIN.
      4. Dominance margin for CONTINUE_NOW: avoids brittle dead-zone drop at blocked=0.25
         when incomplete & actionable are strongly dominant, while rejecting true ambiguity.
    """
    if not isinstance(answers, dict) or not answers:
        return {'decision': 'UNAVAILABLE', 'coherent': False,
                'reason': 'missing_answers', 'conflicting_modes': []}
    raw_p = {k: _finite_prob(answers, k) for k in _EXECUTION_KEYS}
    if any(v is None for v in raw_p.values()):
        return {'decision': 'UNAVAILABLE', 'coherent': False,
                'reason': 'invalid_probabilities', 'conflicting_modes': []}
    p: dict[str, float] = {k: v for k, v in raw_p.items() if v is not None}
    th = thresholds or DEFAULT_THRESHOLDS
    hi, lo = th['high'], th['low']

    # 1. Uniform evidential gate before ANY terminal, blocking, or continuation mode.
    if p['evidence'] < hi:
        return {'decision': 'UNCERTAIN', 'coherent': True,
                'reason': 'insufficient_evidence', 'conflicting_modes': []}

    # 2. Complementary proposition coherence check.
    if (p['complete'] >= hi and p['incomplete'] >= hi) or (
            p['complete'] + p['incomplete'] > 1.0 + COMPLEMENT_CONTRADICTION_EPS):
        return {'decision': 'UNCERTAIN', 'coherent': False,
                'reason': 'contradictory_completion', 'conflicting_modes': ['DONE', 'CONTINUE_NOW']}

    # 3. Mutually exclusive control mode candidates.
    active: list[str] = []
    if p['waiting'] >= hi:
        active.append('WAIT_FOR_EVENT')
    if p['blocked'] >= hi:
        active.append('BLOCKED')
    if p['complete'] >= hi and p['incomplete'] <= lo:
        active.append('DONE')
    max_hold = max(p['blocked'], p['waiting'])
    min_work = min(p['incomplete'], p['actionable'])
    standard_continue = (
        p['incomplete'] >= hi and p['actionable'] >= hi
        and max_hold <= CONTINUE_MAX_CONFLICT
        and (min_work - max_hold) >= CONTINUE_DOMINANCE_MARGIN
    )
    strong_incomplete_continue = (
        p['incomplete'] >= hi and p['complete'] <= lo
        and p['actionable'] >= CONTINUE_STRONG_INCOMPLETE_ACTIONABLE
        and max_hold <= CONTINUE_MAX_CONFLICT
        and (p['incomplete'] - max_hold) >= CONTINUE_DOMINANCE_MARGIN
        and (p['actionable'] - max_hold) >= CONTINUE_ACTIONABLE_MARGIN
    )
    if standard_continue or strong_incomplete_continue:
        active.append('CONTINUE_NOW')

    if len(active) > 1:
        return {'decision': 'UNCERTAIN', 'coherent': False,
                'reason': 'contradictory_modes', 'conflicting_modes': active}
    if len(active) == 1:
        return {'decision': active[0], 'coherent': True,
                'reason': 'dominant_mode', 'conflicting_modes': []}
    return {'decision': 'UNCERTAIN', 'coherent': True,
            'reason': 'indeterminate', 'conflicting_modes': []}


def empty_control_state(revision: int = 0) -> dict[str, Any]:
    """Canonical dynamical controller state for one setpoint revision."""
    return {
        'revision': revision,
        'error_signals': [],
        'stagnation_integral': 0,
        'progress_derivative': 0,
        'oscillation_count': 0,
        'unproductive_continuations': 0,
        'last_error_count': 0,
        'last_mode': 'PENDING',
        'prev_mode': '',
        'last_tool_fingerprint': '',
        'coherence_status': 'unknown',
        'coherence_reason': '',
    }


def compute_error_signals(answers: dict[str, Any] | None,
                          coherence: dict[str, Any] | None = None,
                          thresholds: dict[str, float] | None = None) -> list[str]:
    """Structured categorical discrepancy vector e_k (never a fictitious scalar distance)."""
    if not isinstance(answers, dict) or not answers:
        return []
    th = thresholds or DEFAULT_THRESHOLDS
    hi, lo = th['high'], th['low']
    errors: list[str] = []
    c = _finite_prob(answers, 'coverage')
    k = _finite_prob(answers, 'consistent')
    u = _finite_prob(answers, 'unsupported')
    if c is not None and c <= lo:
        errors.append('low_coverage')
    if k is not None and k <= lo:
        errors.append('inconsistent')
    if u is not None and u >= hi:
        errors.append('unsupported')
    if coherence and not coherence.get('coherent', True):
        errors.append('incoherent_judge')
    e = _finite_prob(answers, 'evidence')
    if e is not None and e < hi:
        errors.append('insufficient_evidence')
    q = _finite_prob(answers, 'incomplete')
    a = _finite_prob(answers, 'actionable')
    if q is not None and q >= hi:
        errors.append('incomplete')
        if a is not None and a <= lo:
            errors.append('unactionable')
    return sorted(set(errors))


def tool_evidence_fingerprint(evidence: list[dict[str, Any]]) -> str:
    """Stable hash of the latest observed tool outcome to detect identical stalled loops."""
    if not evidence:
        return ''
    item = evidence[-1]
    latest = {
        'call': item.get('call', {}).get('text', '') if isinstance(item.get('call'), dict) else '',
        'text': item.get('text', ''),
    }
    return hashlib.sha256(json.dumps(latest, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def update_control_dynamics(
    state: dict[str, Any],
    record: dict[str, Any],
    *,
    tool_fingerprint: str = '',
    is_continuation: bool = False,
    stagnation_threshold: int = DEFAULT_STAGNATION_THRESHOLD,
) -> dict[str, Any]:
    """Advance discrete-time control state (e_k, Delta_k, I_k, oscillation) in place.

    Resets integral/derivative accumulators automatically when the setpoint revision
    changes (anti-windup across setpoint transitions).
    """
    revision = state.get('revision', 0)
    ctrl = state.get('control')
    if not isinstance(ctrl, dict) or ctrl.get('revision') != revision:
        ctrl = empty_control_state(revision)

    decision = record.get('decision', 'UNAVAILABLE')
    coherence = record.get('coherence') or {'coherent': record.get('status') == 'available', 'reason': ''}
    answers = record.get('answers') or {}

    if record.get('status') == 'unavailable' or decision in ('UNAVAILABLE', 'STALE', 'INTERRUPTED'):
        ctrl['coherence_status'] = 'unavailable' if decision == 'UNAVAILABLE' else ctrl.get('coherence_status', 'unknown')
        ctrl['coherence_reason'] = record.get('reason', decision.lower())
        state['control'] = ctrl
        return {**ctrl, 'escalate': False}

    errors = compute_error_signals(answers, coherence)
    prev_errors = list(ctrl.get('error_signals') or [])
    prev_count = len(prev_errors)
    prev_mode = ctrl.get('last_mode', 'PENDING')
    prev_prev_mode = ctrl.get('prev_mode', '')
    prev_fp = ctrl.get('last_tool_fingerprint', '')

    # Progress derivative Delta_k in {-1 (diverging), 0 (flat), +1 (converging)}.
    if decision == 'DONE' or (prev_count > 0 and len(errors) < prev_count):
        derivative = 1
    elif len(errors) > prev_count and prev_mode != 'PENDING':
        derivative = -1
    elif (tool_fingerprint and prev_fp and tool_fingerprint != prev_fp
          and decision != 'CONTINUE_NOW' and len(errors) == 0):
        derivative = 1
    else:
        derivative = 0

    # Stagnation integral I_k with anti-windup cap STAGNATION_MAX.
    # Productive multi-step tool rounds with a NEW tool fingerprint are normal
    # progress, not stagnation; only repeated identical outcomes (same_fp),
    # diverging errors (derivative < 0), or unproductive forced continuations
    # accumulate stagnation.
    integral = int(ctrl.get('stagnation_integral', 0))
    same_fp = bool(tool_fingerprint and prev_fp and tool_fingerprint == prev_fp)
    if decision == 'DONE':
        integral = 0
    elif derivative > 0:
        integral = max(0, integral - 1)
    elif (
        (same_fp and (decision == 'CONTINUE_NOW' or errors))
        or (decision == 'CONTINUE_NOW' and ((is_continuation and derivative <= 0) or derivative < 0))
    ):
        integral = min(STAGNATION_MAX, integral + 1)
    elif decision == 'CONTINUE_NOW' and not prev_fp:
        # First observation with no prior fingerprint starts at 1 so a second
        # identical-fingerprint round immediately registers stagnation (I=2).
        integral = min(STAGNATION_MAX, max(integral, 1))
    elif not same_fp and not is_continuation and integral > 0:
        integral = max(0, integral - 1)

    # Oscillation / limit-cycle detection (A -> B -> A chattering or repeated identical output).
    osc = int(ctrl.get('oscillation_count', 0))
    if decision == 'DONE':
        osc = 0
    elif ((prev_prev_mode and decision == prev_prev_mode and decision != prev_mode
           and decision in ('CONTINUE_NOW', 'UNCERTAIN'))
          or (same_fp and decision == 'CONTINUE_NOW')):
        osc = min(STAGNATION_MAX, osc + 1)
    elif derivative > 0:
        osc = max(0, osc - 1)

    unproductive = int(ctrl.get('unproductive_continuations', 0))
    if is_continuation:
        if derivative <= 0 and decision == 'CONTINUE_NOW':
            unproductive += 1
        elif derivative > 0 or decision == 'DONE':
            unproductive = 0

    ctrl.update({
        'revision': revision,
        'error_signals': errors,
        'stagnation_integral': integral,
        'progress_derivative': derivative,
        'oscillation_count': osc,
        'unproductive_continuations': unproductive,
        'last_error_count': len(errors),
        'prev_mode': prev_mode,
        'last_mode': decision,
        'last_tool_fingerprint': tool_fingerprint or prev_fp,
        'coherence_status': 'coherent' if coherence.get('coherent', True) else 'incoherent',
        'coherence_reason': coherence.get('reason', ''),
    })
    state['control'] = ctrl

    threshold = max(1, int(stagnation_threshold))
    escalate = decision == 'CONTINUE_NOW' and (integral >= threshold or osc >= 2)
    return {**ctrl, 'escalate': escalate}


def _encoded_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8'))


def _trim_text(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return value[:max(0, limit - 16)] + '...[omitted]'
    if isinstance(value, dict) and isinstance(value.get('text'), str):
        if len(value['text']) <= limit:
            return value
        return {**value, 'text': value['text'][:max(0, limit - 16)] + '...[omitted]', 'truncated': True}
    return value


def budget_evidence(envelope: dict[str, Any], max_bytes: int = 22000) -> dict[str, Any]:
    """Progressively trim structured evidence while preserving JSON schema & fidelity_context.

    Unlike a blind string fallback, keeps intent, fidelity_context, authoritative_user_edits,
    declared_transition, and budget as structured JSON keys under the byte cap.
    """
    data = copy.deepcopy(envelope)
    if _encoded_size(data) <= max_bytes:
        return data

    trimmed_fields: list[str] = []

    # Stage 1: trim low-signal instructions and verbose candidate prose FIRST,
    # before sacrificing direct execution evidence in tool_results/tool_ledger.
    for key, limit in (('instructions', 300), ('candidate', 1200)):
        if key in data:
            data[key] = _trim_text(data[key], limit)
            trimmed_fields.append(key)
    if _encoded_size(data) <= max_bytes:
        data['budget_trimmed'] = trimmed_fields
        return data

    # Stage 2: tighten tool_results excerpts (keep newest 4, preserve tool_ledger/artifacts/pinned_specs).
    if isinstance(data.get('tool_results'), list) and data['tool_results']:
        results = data['tool_results']
        if len(results) > 4:
            data['omitted_tool_results'] = data.get('omitted_tool_results', 0) + (len(results) - 4)
            results = results[-4:]
        data['tool_results'] = [
            {**r, 'text': _trim_text(r.get('text', ''), 800),
             'call': _trim_text(r.get('call', ''), 200)} if isinstance(r, dict) else r
            for r in results
        ]
        trimmed_fields.append('tool_results')
        if _encoded_size(data) <= max_bytes:
            data['budget_trimmed'] = trimmed_fields
            return data

    # Stage 3: trim original_user_expressions inside fidelity_context (preserve first + latest 2)
    # and generic top-level 'sources' lists.
    def _trim_sources(items: list[Any], char_limit: int) -> tuple[list[Any], int]:
        kept = items if len(items) <= 3 else [items[0], *items[-2:]]
        dropped = max(0, len(items) - len(kept))
        out = [_trim_text(s, char_limit) if isinstance(s, (str, dict)) else s for s in kept]
        return out, dropped

    fc = data.get('fidelity_context')
    if isinstance(fc, dict) and isinstance(fc.get('original_user_expressions'), list):
        kept, dropped = _trim_sources(fc['original_user_expressions'], 600)
        fc['original_user_expressions'] = kept
        if dropped:
            data['omitted_sources'] = data.get('omitted_sources', 0) + dropped
        trimmed_fields.append('original_user_expressions')
    if isinstance(data.get('sources'), list):
        kept, dropped = _trim_sources(data['sources'], 600)
        data['sources'] = kept
        if dropped:
            data['omitted_sources'] = data.get('omitted_sources', 0) + dropped
        trimmed_fields.append('sources')
    if _encoded_size(data) <= max_bytes:
        data['budget_trimmed'] = trimmed_fields
        return data

    # Stage 4: tighten remaining text values recursively without destroying top-level keys.
    def _tighten(obj: Any, char_limit: int, depth: int = 0) -> Any:
        if isinstance(obj, str):
            return _trim_text(obj, char_limit)
        if isinstance(obj, list):
            return [_tighten(x, char_limit, depth + 1) for x in obj[:4]]
        if isinstance(obj, dict):
            return {k: _tighten(v, char_limit, depth + 1) for k, v in obj.items()}
        return obj

    for char_limit in (400, 200, 100):
        data = _tighten(data, char_limit)
        data['budget_trimmed'] = sorted(set(trimmed_fields + ['recursive_trim']))
        data['omitted_evidence'] = True
        if _encoded_size(data) <= max_bytes:
            return data

    # Final hard safety net (only if thousands of tiny keys exist).
    compact = {
        'intent': data.get('intent'),
        'fidelity_context': data.get('fidelity_context'),
        'declared_transition': data.get('declared_transition'),
        'budget': data.get('budget'),
        'omitted_structure': True,
        'budget_trimmed': sorted(set(trimmed_fields + ['hard_cap'])),
    }
    return compact if _encoded_size(compact) <= max_bytes else {
        'bounded_evidence': _trim_text(json.dumps(compact, ensure_ascii=False), max(512, max_bytes - 512)),
        'omitted_structure': True,
    }
