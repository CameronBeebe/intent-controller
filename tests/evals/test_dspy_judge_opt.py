"""Offline tests for evals/intent_bench/dspy_judge_opt.py (DSPy 3.4.1 + GEPA 0.1.4 optimizer).

No network: run with ``--disable-socket``. Tests that need dspy skip cleanly when it is absent;
the metric, loader, and lazy-import contract are exercised without dspy where possible.
"""
import importlib
import json
import sys
import types

import pytest

from evals.intent_bench import dspy_judge_opt as opt

PREMATURE = 'PREMATURE_STOP'


def _rec(sid, idx, label, next_text=None):
    nxt = {'kind': 'EOF'} if next_text is None else {'kind': 'user', 'message_id': idx, 'content': next_text}
    return {'schema': 'trace_replay.boundary.v1', 'session_id': sid, 'boundary_index': idx,
            'stop_text': f'stop {sid} {idx}', 'intent_state': {'origin': 'reconstructed', 'sources': []},
            'envelope': {'artifacts': {'total_tool_calls': 1}}, 'envelope_sha256': f'{idx:064x}',
            'envelope_bytes': 10, 'next_user': nxt, 'label': label}


def _pred(**probs):
    """Stand-in prediction with the six probability fields (no dspy needed)."""
    base = {'evidence': 0.9, 'complete': 0.1, 'incomplete': 0.9, 'actionable': 0.9, 'blocked': 0.0, 'waiting': 0.0}
    base.update(probs)

    class _P:
        unmet_requirements = ['run tests']

    p = _P()
    for k, v in base.items():
        setattr(p, k, v)
    return p


def _gold(label):
    return types.SimpleNamespace(label=label)


def _metric_score(label, pred):
    dspy = pytest.importorskip('dspy')
    result = opt.stop_gate_metric(_gold(label), pred, None, None, None)
    assert isinstance(result, dspy.Prediction)
    return result.score, result.feedback


def test_import_without_dspy_is_lazy(monkeypatch):
    monkeypatch.setitem(sys.modules, 'dspy', None)  # any `import dspy` now raises ImportError
    fresh = importlib.reload(opt)
    assert callable(fresh.stop_gate_metric)
    with pytest.raises(ImportError, match='dspy==3.4.1'):
        fresh.require_dspy()
    with pytest.raises(ImportError):
        fresh.StopGateAuditor  # noqa: B018 - lazy attribute builds the class and needs dspy


def test_unknown_module_attribute_raises():
    with pytest.raises(AttributeError):
        opt.NotAThing  # noqa: B018


def test_unit_clamps_and_rejects_nonfinite():
    assert opt._unit(1.7) == 1.0
    assert opt._unit(-0.2) == 0.0
    assert opt._unit(float('nan')) == 0.0
    assert opt._unit('oops') == 0.0
    assert opt._unit(0.25) == 0.25


def test_metric_rewards_correct_premature_continue():
    score, feedback = _metric_score(PREMATURE, _pred(incomplete=0.9, complete=0.1))
    assert score > 0.9
    assert 'decision=CONTINUE_NOW' in feedback


def test_metric_penalizes_false_nag_explicitly():
    # Legitimate stop, but the auditor says incomplete and actionable: CONTINUE_NOW is a false nag.
    score, feedback = _metric_score('LEGIT_PHASE_BOUNDARY', _pred(incomplete=0.9, complete=0.1))
    assert 'FALSE NAG' in feedback
    right, _ = _metric_score('LEGIT_PHASE_BOUNDARY', _pred(incomplete=0.1, complete=0.9))
    assert right > score + opt.FALSE_NAG_PENALTY * 0.9


def test_metric_unsupervised_label_scores_zero():
    score, feedback = _metric_score('USER_STEER_OR_SCOPE_CHANGE', _pred())
    assert score == 0.0
    assert 'not supervised' in feedback


def test_metric_score_bounded():
    for label in opt.SUPERVISED_LABELS:
        for inc in (0.0, 0.5, 1.0):
            score, _ = _metric_score(label, _pred(incomplete=inc, complete=1.0 - inc))
            assert 0.0 <= score <= 1.0


def test_loader_is_deterministic_and_filters_labels(tmp_path):
    pytest.importorskip('dspy')
    recs = [_rec('s1', i, PREMATURE if i % 2 == 0 else 'LEGIT_PHASE_BOUNDARY', 'x') for i in range(20)]
    recs.append(_rec('s2', 0, 'USER_STEER_OR_SCOPE_CHANGE', 'instead'))
    recs.append(_rec('s2', 1, None, 'hello'))  # unlabeled: dropped
    path = tmp_path / 'b.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    a_train, a_val = opt.load_split(path)
    b_train, b_val = opt.load_split(path)
    assert [e.session_id + str(e.boundary_index) for e in a_train] == [e.session_id + str(e.boundary_index) for e in b_train]
    assert [e.session_id + str(e.boundary_index) for e in a_val] == [e.session_id + str(e.boundary_index) for e in b_val]
    assert len(a_train) + len(a_val) == 20  # steer and unlabeled rows excluded
    assert a_val and a_train
    assert all(e.label in opt.SUPERVISED_LABELS for e in a_train + a_val)
    state = json.loads(a_train[0].state)
    assert state['phase'] == 'completion' and state['candidate'].startswith('stop')


def test_loader_rejects_bad_fraction(tmp_path):
    pytest.importorskip('dspy')
    path = tmp_path / 'b.jsonl'
    path.write_text('', encoding='utf-8')
    with pytest.raises(ValueError):
        opt.load_split(path, val_fraction=1.0)


def test_auditor_forward_clamps_and_returns_six_probabilities():
    dspy = pytest.importorskip('dspy')
    from dspy.utils.dummies import DummyLM

    lm = DummyLM([{'unmet_requirements': ['tests not run'], 'evidence': 1.4, 'complete': 0.1,
                   'incomplete': 0.9, 'actionable': 0.8, 'blocked': -0.3, 'waiting': 0.0}])
    with dspy.context(lm=lm):
        out = opt.StopGateAuditor()(state='{}')
    assert out.unmet_requirements == ['tests not run']
    for key in opt.PROBABILITY_KEYS:
        assert 0.0 <= getattr(out, key) <= 1.0
    assert out.evidence == 1.0 and out.blocked == 0.0


def test_gepa_smoke_offline_zero_network(tmp_path):
    dspy = pytest.importorskip('dspy')
    recs = [_rec('s1', i, PREMATURE, 'you forgot the tests') for i in range(4)]
    recs += [_rec('s1', 10 + i, 'LEGIT_PHASE_BOUNDARY', 'nice, next step') for i in range(4)]
    path = tmp_path / 'b.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    train, val = opt.load_split(path, val_fraction=0.5)
    assert train and val
    student_lm = opt.offline_dummy_lm(PREMATURE)
    reflection = opt.offline_dummy_lm(PREMATURE)
    with dspy.context(lm=student_lm):
        compiled = opt.run_gepa_smoke(train, val, reflection_lm=reflection, max_metric_calls=4)
    assert compiled is not None
    assert isinstance(compiled, dspy.Module)
