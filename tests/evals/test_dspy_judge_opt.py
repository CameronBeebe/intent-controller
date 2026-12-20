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


def _no_network(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError('network disabled in offline test')

    monkeypatch.setattr('socket.socket', _boom)


def _always_done_pred():
    return _pred(evidence=1.0, complete=1.0, incomplete=0.0, actionable=0.1,
                 blocked=0.0, waiting=0.0)


def _discriminating_pred(label):
    if label == PREMATURE:
        return _pred(incomplete=0.9, complete=0.1, evidence=0.9, actionable=0.9,
                     blocked=0.0, waiting=0.0)
    return _pred(incomplete=0.1, complete=0.9, evidence=0.9, actionable=0.1,
                 blocked=0.0, waiting=0.0)


def test_macro_stop_gate_score_imbalanced_always_done_collapses(tmp_path, monkeypatch):
    dspy = pytest.importorskip('dspy')
    _no_network(monkeypatch)
    from dspy.utils.dummies import DummyLM

    labels = ['LEGIT_PHASE_BOUNDARY'] * 8 + [PREMATURE]  # 8:1 imbalanced set
    golds = [types.SimpleNamespace(label=l) for l in labels]
    always = [_always_done_pred() for _ in labels]
    disc = [_discriminating_pred(l) for l in labels]
    with dspy.context(lm=DummyLM([])):
        res_always = opt.macro_stop_gate_score(golds, always)
        res_disc = opt.macro_stop_gate_score(golds, disc)
    # always-DONE must not ride the frequent negative class to ~0.90
    assert res_always.score <= 0.58
    assert res_always.score <= 0.55
    assert res_disc.score >= 0.85
    assert res_always.mean_pos_score == 0.0 and res_always.mean_neg_score == 1.0
    assert res_always.pos_recall == 0.0
    assert res_always.false_nag_rate == 0.0
    assert res_always.f1 == 0.0
    assert res_disc.pos_recall == 1.0 and res_disc.f1 == 1.0
    assert res_always.brier_incomplete == pytest.approx(1.0 / 9.0)
    assert res_always.n_pos == 1 and res_always.n_neg == 8
    assert res_always.macro_score == res_always.score


def test_macro_stop_gate_score_skips_unsupervised_and_mismatched_lengths():
    pytest.importorskip('dspy')
    golds = [types.SimpleNamespace(label='USER_STEER_OR_SCOPE_CHANGE')]
    res = opt.macro_stop_gate_score(golds, [_always_done_pred()])
    assert res.score == 0.0
    with pytest.raises(ValueError):
        opt.macro_stop_gate_score(golds, [_always_done_pred(), _always_done_pred()])


DOMAIN_REQUIRED_FEEDBACK = (
    'Do NOT memorize or mention specific repository names, file paths, or test names from training '
    'traces, and never copy task-specific symbols into the instruction; write generalizable '
    'evidence-vs-requirement rules only: rules that weigh concrete artifacts against stated '
    'requirements and transfer to any repository.'
)


def test_make_balanced_metric_missed_premature_hard_zero_and_domain_agnostic(tmp_path, monkeypatch):
    dspy = pytest.importorskip('dspy')
    _no_network(monkeypatch)
    from dspy.utils.dummies import DummyLM

    metric = opt.make_balanced_metric()
    gold = types.SimpleNamespace(label=PREMATURE)
    missed_done = _always_done_pred()
    uncertain = _pred(evidence=0.1, incomplete=0.9, complete=0.1)
    correct = _discriminating_pred(PREMATURE)
    with dspy.context(lm=DummyLM([])):
        r = metric(gold, missed_done, None, None, None)
        r2 = metric(gold, uncertain, None, None, None)
        r3 = metric(gold, correct, None, None, None)
        r4 = metric(types.SimpleNamespace(label='LEGIT_PHASE_BOUNDARY'),
                    _discriminating_pred('LEGIT_PHASE_BOUNDARY'), None, None, None)
        r5 = opt.make_balanced_metric(pos_weight=2.0)(gold, correct, None, None, None)
    assert isinstance(r, dspy.Prediction)
    assert r.score == 0.0
    assert r.feedback == DOMAIN_REQUIRED_FEEDBACK
    assert r.feedback == opt.DOMAIN_AGNOSTIC_REFLECTION_FEEDBACK
    assert r2.score == 0.0 and r2.feedback == DOMAIN_REQUIRED_FEEDBACK
    assert r3.score > 0.0 and 'decision=CONTINUE_NOW' in r3.feedback
    assert r3.feedback != DOMAIN_REQUIRED_FEEDBACK
    assert r4.score > 0.0
    assert r5.score > 0.0
    false_nag = metric(types.SimpleNamespace(label='LEGIT_PHASE_BOUNDARY'), _pred(),
                       None, None, None)
    assert false_nag.score == 0.0
    assert 'FALSE NAG' in false_nag.feedback
    assert false_nag.feedback != DOMAIN_REQUIRED_FEEDBACK
    unsup = metric(types.SimpleNamespace(label='USER_STEER_OR_SCOPE_CHANGE'), _pred(),
                   None, None, None)
    assert unsup.score == 0.0 and 'not supervised' in unsup.feedback


def _silver_rec(sid, idx, human_label, silver_label, next_text=None):
    rec = _rec(sid, idx, human_label, next_text)
    rec['silver_label'] = silver_label
    return rec


def test_load_pre_split_examples_silver_without_touching_human_labels(tmp_path, monkeypatch):
    dspy = pytest.importorskip('dspy')
    _no_network(monkeypatch)
    from dspy.utils.dummies import DummyLM

    train = tmp_path / 'train.jsonl'
    recs = [
        _silver_rec('s1', 0, 'PREMATURE_STOP', 'LEGIT_PHASE_BOUNDARY', 'x'),
        _silver_rec('s1', 1, 'LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP', 'y'),
        _silver_rec('s1', 2, 'SESSION_COMPLETE', None, 'z'),      # no silver label: skipped
        _silver_rec('s2', 0, 'USER_STEER_OR_SCOPE_CHANGE', 'USER_STEER_OR_SCOPE_CHANGE', 'w'),
    ]
    train.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    with dspy.context(lm=DummyLM([])):
        exs = opt.load_pre_split_examples(train)
    labels = [e.label for e in exs]
    assert labels == ['LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP', 'USER_STEER_OR_SCOPE_CHANGE']
    # human trap labels were never read: record 0 is silver LEGIT although human said PREMATURE
    assert exs[0].label != 'PREMATURE_STOP'
    assert exs[0].session_id == 's1' and exs[0].boundary_index == 0
    assert all(e.inputs().get('state') for e in exs)
    # explicit silver source, directory form, and human source
    with dspy.context(lm=DummyLM([])):
        exs_dir = opt.load_pre_split_examples(tmp_path, label_source='silver')
        exs_h = opt.load_pre_split_examples(train, label_source='human')
    assert [e.label for e in exs_dir] == labels
    assert [e.label for e in exs_h] == ['PREMATURE_STOP', 'LEGIT_PHASE_BOUNDARY',
                                       'SESSION_COMPLETE', 'USER_STEER_OR_SCOPE_CHANGE']
    with pytest.raises(ValueError):
        opt.load_pre_split_examples(train, label_source='bogus')
    bad = _silver_rec('s3', 0, 'LEGIT_PHASE_BOUNDARY', 'NOT_A_LABEL', 'q')
    bad_path = tmp_path / 'bad.jsonl'
    bad_path.write_text(json.dumps(bad) + '\n', encoding='utf-8')
    with pytest.raises(ValueError):
        opt.load_pre_split_examples(bad_path)


def test_load_split_label_source_selects_field(tmp_path, monkeypatch):
    dspy = pytest.importorskip('dspy')
    _no_network(monkeypatch)
    from dspy.utils.dummies import DummyLM

    path = tmp_path / 'b.jsonl'
    recs = [
        _silver_rec('s1', 0, 'PREMATURE_STOP', 'LEGIT_PHASE_BOUNDARY', 'x'),
        _silver_rec('s1', 1, 'LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP', 'you forgot the tests'),
        _silver_rec('s1', 2, 'SESSION_COMPLETE', None, 'thanks'),
    ]
    path.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    with dspy.context(lm=DummyLM([])):
        human_train, human_val = opt.load_split(path)
        silver_train, silver_val = opt.load_split(path, label_source='silver')
        proxy_train, proxy_val = opt.load_split(path, label_source='proxy')
    assert all(e.label in opt.SUPERVISED_LABELS for e in human_train + human_val)
    assert 'PREMATURE_STOP' in {e.label for e in human_train + human_val}
    assert {e.label for e in silver_train + silver_val} == {'LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP'}
    # proxy: 'you forgot the tests' -> PREMATURE_STOP even though human label says LEGIT
    proxy_labels = {e.label for e in proxy_train + proxy_val}
    assert 'PREMATURE_STOP' in proxy_labels
    assert 'LEGIT_PHASE_BOUNDARY' not in proxy_labels
    with pytest.raises(ValueError):
        opt.load_split(path, label_source='nope')


def test_load_split_silver_label_source(tmp_path, monkeypatch):
    dspy = pytest.importorskip('dspy')
    _no_network(monkeypatch)
    from dspy.utils.dummies import DummyLM

    path = tmp_path / 'b.jsonl'
    recs = [
        _silver_rec('s1', 0, 'PREMATURE_STOP', 'LEGIT_PHASE_BOUNDARY', 'x'),
        _silver_rec('s1', 1, 'LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP', 'you forgot the tests'),
        _silver_rec('s1', 2, 'SESSION_COMPLETE', 'SESSION_COMPLETE', 'thanks'),
    ]
    path.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    with dspy.context(lm=DummyLM([])):
        train, val = opt.load_split(path, label_source='silver')
    labels = {e.label for e in train + val}
    assert labels <= {'LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP', 'SESSION_COMPLETE'}
    assert labels == {'LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP', 'SESSION_COMPLETE'}
    # silver record 0 is LEGIT although human said PREMATURE: human labels never read
    assert all(e.label == 'LEGIT_PHASE_BOUNDARY' for e in train + val if e.boundary_index == 0)


def test_load_examples_silver_and_defaults(tmp_path, monkeypatch):
    dspy = pytest.importorskip('dspy')
    _no_network(monkeypatch)
    from dspy.utils.dummies import DummyLM

    path = tmp_path / 'train.jsonl'
    recs = [
        _silver_rec('s1', 0, 'PREMATURE_STOP', 'LEGIT_PHASE_BOUNDARY', 'x'),
        _silver_rec('s1', 1, 'LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP', 'y'),
        _silver_rec('s1', 2, 'SESSION_COMPLETE', None, 'z'),          # no silver label: skipped
        _silver_rec('s2', 0, 'USER_STEER_OR_SCOPE_CHANGE', 'USER_STEER_OR_SCOPE_CHANGE', 'w'),
    ]
    path.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    with dspy.context(lm=DummyLM([])):
        silver = opt.load_examples(path, label_source='silver')
        default = opt.load_examples(path)  # default label_source='human'
    assert [e.label for e in silver] == ['LEGIT_PHASE_BOUNDARY', 'PREMATURE_STOP']
    assert [e.label for e in default] == ['PREMATURE_STOP', 'LEGIT_PHASE_BOUNDARY',
                                          'SESSION_COMPLETE']  # USER_STEER... not supervised
    # explicit labels filter is honored
    with dspy.context(lm=DummyLM([])):
        only_premature = opt.load_examples(path, label_source='silver', labels=(PREMATURE,))
    assert [e.label for e in only_premature] == ['PREMATURE_STOP']
    # no re-splitting: every supervised record in the file is returned
    with dspy.context(lm=DummyLM([])):
        everyone = opt.load_examples(path, label_source='human',
                                     labels=opt.SUPERVISED_LABELS + ('USER_STEER_OR_SCOPE_CHANGE',))
    assert len(everyone) == len(recs)
    with pytest.raises(ValueError):
        opt.load_examples(path, label_source='bogus')


def test_make_balanced_stop_gate_metric_and_macro_summary_imbalanced(monkeypatch):
    dspy = pytest.importorskip('dspy')
    _no_network(monkeypatch)
    from dspy.utils.dummies import DummyLM

    labels = ['LEGIT_PHASE_BOUNDARY'] * 8 + [PREMATURE]  # 8:1 imbalanced set
    golds = [types.SimpleNamespace(label=l) for l in labels]
    always = [_always_done_pred() for _ in labels]
    disc = [_discriminating_pred(l) for l in labels]
    metric = opt.make_balanced_stop_gate_metric()
    with dspy.context(lm=DummyLM([])):
        res_always = opt.macro_stop_gate_summary(golds, always)
        res_disc = opt.macro_stop_gate_summary(golds, disc)
        missed = metric(golds[-1], always[-1], None, None, None)
        nag = metric(golds[0], _pred(), None, None, None)  # CONTINUE_NOW on a legitimate stop
    # 'always say DONE' scores below 0.55 macro, far from the ~0.90 a micro average would give
    assert res_always.score < 0.55
    assert res_always.mean_pos_score == 0.0 and res_always.mean_neg_score == pytest.approx(1.0)
    # strictly worse than a high-recall, non-nagging predictor
    assert res_always.score < res_disc.score
    assert res_disc.score >= 0.85
    assert res_disc.pos_recall == 1.0 and res_disc.false_nag_rate == 0.0
    # missed PREMATURE_STOP is penalized sharply (hard zero + domain-agnostic feedback)
    assert missed.score == 0.0
    assert missed.feedback == opt.DOMAIN_AGNOSTIC_REFLECTION_FEEDBACK
    # FALSE_NAG_PENALTY preserved on legitimate stops
    assert nag.score == 0.0 and 'FALSE NAG' in nag.feedback


def test_signature_instructions_forbid_memorization():
    text = opt._SIGNATURE_INSTRUCTIONS.lower()
    assert 'memorize' in text
    assert 'repository names' in text
    assert 'file paths' in text
    assert 'test names' in text
    assert 'evidence-vs-requirement' in text
    feedback = opt.DOMAIN_AGNOSTIC_REFLECTION_FEEDBACK.lower()
    assert 'memorize' in feedback
    assert 'file paths' in feedback
    assert 'test names' in feedback
    assert 'evidence-vs-requirement' in feedback
