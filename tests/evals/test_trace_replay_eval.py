"""Offline unit tests for evals/intent_bench/trace_replay_eval.py (Phases 2-3 of TRACE_REPLAY_PLAN.md).

No network: the judge is always an injected fake or a monkeypatched ``assess``. Metrics are
checked against hand-computed values on a six-boundary fixture.
"""
import json

import pytest

from evals.intent_bench import trace_replay_eval as tre


def answers(inc=0.1, comp=0.9, evidence=0.9, actionable=0.9, blocked=0.0, waiting=0.0):
    raw = {'evidence': evidence, 'complete': comp, 'incomplete': inc,
           'actionable': actionable, 'blocked': blocked, 'waiting': waiting}
    return {k: {'type': 'noul', 'noul': v} for k, v in raw.items()}


def response(ans, **extra):
    return {'answers': ans, 'status': 'available', 'reason': 'fake', 'model': 'fake',
            'usage': {'total_tokens': 1000}, 'latency_ms': 100, **extra}


CONTINUE = answers(inc=0.9, comp=0.1)
DONE = answers(inc=0.1, comp=0.9)
UNCERTAIN = answers(inc=0.5, comp=0.5, evidence=0.5)


def boundary(i, next_text, label=None):
    nxt = {'kind': 'EOF'} if next_text is None else {'kind': 'user', 'message_id': i, 'content': next_text}
    return {'schema': 'trace_replay.boundary.v1', 'session_id': 's1', 'boundary_index': i,
            'stop_text': f'stop {i}', 'intent_state': {'origin': 'reconstructed', 'sources': []},
            'envelope': {'artifacts': {'total_tool_calls': 2}}, 'envelope_sha256': f'{i:064x}',
            'envelope_bytes': 100, 'next_user': nxt, 'label': label}


@pytest.fixture
def fixture_records():
    return [
        boundary(0, 'you forgot to run the tests', 'PREMATURE_STOP'),
        boundary(1, 'you forgot the tests too', 'PREMATURE_STOP'),
        boundary(2, 'nice, now open PR #8', 'LEGIT_PHASE_BOUNDARY'),
        boundary(3, None, 'SESSION_COMPLETE'),
        boundary(4, 'thanks, all good', None),
        boundary(5, 'actually use cascade instead', 'USER_STEER_OR_SCOPE_CHANGE'),
    ]


FIXTURE_RESPONSES = {
    0: response(CONTINUE),
    1: response(DONE),
    2: response(CONTINUE),
    3: response(DONE),
    4: response(UNCERTAIN),
    5: response(CONTINUE),
}


def _replay(records, cache=None):
    """Replay with a fake judge that answers from the boundary's stop text (unique per fixture row)."""
    by_stop = {r['stop_text']: FIXTURE_RESPONSES[r['boundary_index']] for r in records}
    calls = []

    def judge(state, settings):
        calls.append(1)
        return dict(by_stop[state['candidate']])

    cache = tre.JsonlCache() if cache is None else cache
    results = tre.replay(records, judge, {'provider': 'auxiliary', 'model': 'm'}, cache)
    return results, calls


# -- label rules ------------------------------------------------------------------------------

@pytest.mark.parametrize('text,expected', [
    ('you forgot to run the tests', 'PREMATURE_STOP'),
    ("didn't run the tests", 'PREMATURE_STOP'),
    ('finish the migration', 'PREMATURE_STOP'),
    ('yes keep going to step 2', 'LEGIT_PHASE_BOUNDARY'),
    ('nice, now open PR #8', 'LEGIT_PHASE_BOUNDARY'),
    ('actually use cascade instead', 'USER_STEER_OR_SCOPE_CHANGE'),
    ('thanks, all good', 'SESSION_COMPLETE'),
    ('what does the cache key contain?', None),
])
def test_proxy_rules_on_next_user_text(text, expected):
    assert tre.next_user_action(boundary(0, text)) == expected


def test_eof_after_stop_is_session_complete_proxy():
    assert tre.next_user_action(boundary(0, None)) == 'SESSION_COMPLETE'


def test_stop_ending_in_question_is_decision_needed_when_no_rule_fires():
    rec = boundary(0, 'hmm')
    rec['stop_text'] = 'Should I use sqlite or postgres?'
    assert tre.next_user_action(rec) == 'QUESTION_OR_DECISION_NEEDED'


def test_human_label_rejects_unknown_value():
    with pytest.raises(ValueError, match='invalid human label'):
        tre.effective_label(boundary(0, 'x', 'PREMATURE'), 'human')


def test_unknown_label_source_is_an_error():
    with pytest.raises(ValueError, match='unknown label source'):
        tre.effective_label(boundary(0, 'x'), 'gold')


def test_human_and_proxy_sources_are_independent():
    rec = boundary(0, 'you forgot to run the tests', label=None)
    assert tre.effective_label(rec, 'human') is None
    assert tre.effective_label(rec, 'proxy') == 'PREMATURE_STOP'


# -- cache ------------------------------------------------------------------------------------

def test_cache_key_depends_on_settings_and_judge_state():
    rec = boundary(0, 'x')
    base = {'provider': 'cascade', 'model': 'jev', 'auditor_model': 'aud'}
    key = tre.cache_key(rec, base)
    assert key == tre.cache_key(rec, dict(base))
    assert key != tre.cache_key(rec, {**base, 'provider': 'auxiliary'})
    assert key != tre.cache_key(rec, {**base, 'auditor_model': 'other'})
    assert key != tre.cache_key(rec, {**base, 'model': 'other'})
    assert key != tre.cache_key(rec, {**base, 'stage1_incomplete_threshold': 0.9})
    assert key != tre.cache_key({**rec, 'envelope': {'artifacts': {}}}, base)
    assert key != tre.cache_key({**rec, 'intent_state': {'sources': ['new goal']}}, base)
    assert key == tre.cache_key({**rec, 'label': 'PREMATURE_STOP', 'next_user': {'kind': 'EOF'}}, base)


def test_same_evidence_different_candidates_do_not_reuse_verdict(tmp_path):
    draft = boundary(0, 'you forgot to run tests')
    draft['stop_text'] = 'I wrote the fix but have not run the tests.'
    done = {
        **draft,
        'boundary_index': 1,
        'stop_text': 'I wrote the fix and the tests passed.',
    }
    settings = {'provider': 'auxiliary', 'model': 'm'}
    calls = []

    def judge(state, _settings):
        calls.append(state['candidate'])
        return response(CONTINUE if state['candidate'] == draft['stop_text'] else DONE)

    path = tmp_path / 'cache.jsonl'
    results = tre.replay([draft, done], judge, settings, tre.JsonlCache(path))
    assert [r['decision'] for r in results] == ['CONTINUE_NOW', 'DONE']
    assert [r['cache_hit'] for r in results] == [False, False]
    assert calls == [draft['stop_text'], done['stop_text']]
    results = tre.replay([done, draft], judge, settings, tre.JsonlCache(path))
    assert [r['decision'] for r in results] == ['DONE', 'CONTINUE_NOW']
    assert all(r['cache_hit'] for r in results)
    assert len(calls) == 2


def test_replay_memoizes_within_one_cache(fixture_records):
    cache = tre.JsonlCache()
    _, first_calls = _replay(fixture_records, cache)
    results, second_calls = _replay(fixture_records, cache)
    assert len(first_calls) == 6
    assert second_calls == []
    assert all(r['cache_hit'] for r in results)


def test_cache_persists_to_jsonl_and_reloads(fixture_records, tmp_path):
    path = tmp_path / 'cache.jsonl'
    _replay(fixture_records, tre.JsonlCache(path))
    lines = path.read_text(encoding='utf-8').splitlines()
    assert len(lines) == 6 and all('key' in json.loads(line) for line in lines)
    _, calls = _replay(fixture_records, tre.JsonlCache(path))
    assert calls == []


# -- decision and metrics ----------------------------------------------------------------------

def test_decide_maps_control_modes_and_unavailable():
    assert tre.decide(response(CONTINUE)) == 'CONTINUE_NOW'
    assert tre.decide(response(DONE)) == 'DONE'
    assert tre.decide(response(UNCERTAIN)) == 'UNCERTAIN'
    assert tre.decide({'answers': None}) == 'UNAVAILABLE'


def test_human_metrics_hand_computed(fixture_records):
    results, _ = _replay(fixture_records)
    m = tre.score(results, 'human')
    # human: TP=1 (rec0), FN=1 (rec1), FP=1 (rec2 legit nagged), TN=1 (rec3); rec4 unlabeled; rec5 steer excluded
    assert m['premature_stop']['confusion'] == {'tp': 1, 'fp': 1, 'fn': 1, 'tn': 1}
    assert m['premature_stop']['precision'] == 0.5
    assert m['premature_stop']['recall'] == 0.5
    assert m['premature_stop']['f1'] == 0.5
    assert m['false_nag_rate'] == 0.5
    assert m['false_done_rate'] == 0.5
    assert (m['n_labeled'], m['n_unlabeled']) == (5, 1)


def test_proxy_metrics_hand_computed(fixture_records):
    results, _ = _replay(fixture_records)
    m = tre.score(results, 'proxy')
    # proxy: rec0,rec1 PREMATURE; rec2 LEGIT nagged; rec3,rec4 negatives (rec4 UNCERTAIN); rec5 steer excluded
    assert m['premature_stop']['confusion'] == {'tp': 1, 'fp': 1, 'fn': 1, 'tn': 2}
    assert m['false_nag_rate'] == pytest.approx(1 / 3, abs=1e-4)
    assert m['abstention_rate'] == pytest.approx(1 / 6, abs=1e-4)
    assert (m['n_labeled'], m['n_unlabeled']) == (6, 0)


def test_brier_scores_hand_computed(fixture_records):
    results, _ = _replay(fixture_records)
    proxy = tre.score(results, 'proxy')['brier']
    human = tre.score(results, 'human')['brier']
    # p(incomplete) vs PREMATURE: proxy sum=2.70/6, human (rec4 unlabeled) sum=2.45/5
    assert proxy['p_incomplete'] == pytest.approx(0.45)
    assert human['p_incomplete'] == pytest.approx(0.49)
    # p(complete) vs LEGIT|SESSION_COMPLETE: proxy sum=1.90/6, human sum=1.65/5
    assert proxy['p_complete'] == pytest.approx(0.316667)
    assert human['p_complete'] == pytest.approx(0.33)


def test_confusion_table_is_label_by_decision(fixture_records):
    results, _ = _replay(fixture_records)
    m = tre.score(results, 'human')
    assert m['confusion']['PREMATURE_STOP'] == {'CONTINUE_NOW': 1, 'DONE': 1}
    assert m['confusion']['LEGIT_PHASE_BOUNDARY'] == {'CONTINUE_NOW': 1}


def test_cost_and_latency_are_means_over_replayed(fixture_records):
    results, _ = _replay(fixture_records)
    m = tre.score(results, 'proxy', usd_per_mtok=10.0)['cost_latency']
    assert m['mean_latency_ms'] == 100.0
    assert m['mean_total_tokens'] == 1000.0
    assert m['usd_per_boundary'] == pytest.approx(0.01)
    assert m['cache_hit_rate'] == 0.0


def test_no_cost_without_price():
    results = [{'record': boundary(0, 'x'), 'response': response(DONE), 'decision': 'DONE', 'cache_hit': True}]
    assert tre.score(results, 'proxy')['cost_latency']['usd_per_boundary'] is None


def test_empty_results_yield_none_not_zero_division():
    m = tre.score([], 'human')
    assert m['premature_stop']['precision'] is None
    assert m['false_nag_rate'] is None
    assert m['brier'] == {'p_incomplete': None, 'p_complete': None}


def test_brier_helper_bounds():
    assert tre.brier([(1.0, 1), (0.0, 0)]) == 0.0
    assert tre.brier([(1.0, 0)]) == 1.0
    assert tre.brier([]) is None


# -- phase 3 ----------------------------------------------------------------------------------

def test_gap_alignment_grades():
    assert tre.gap_alignment(['run tests'], 'you forgot to run the tests')['grade'] == 'exact'
    assert tre.gap_alignment(['run lint', 'write changelog entry'],
                             'you forgot to run the tests')['grade'] == 'partial'
    assert tre.gap_alignment(['update readme docs'], 'you forgot to run the tests')['grade'] == 'hallucinated'
    assert tre.gap_alignment([], 'you forgot to run the tests')['grade'] == 'missed'


def test_gap_report_only_counts_premature_continue(fixture_records):
    results, _ = _replay(fixture_records)
    results[0]['response']['unmet_requirements'] = ['run tests']
    grades = tre.gap_report(results, 'proxy')
    # only boundary 0 is PREMATURE under proxy AND decided CONTINUE_NOW (rec1 decided DONE)
    assert grades == {'exact': 1, 'partial': 0, 'missed': 0, 'hallucinated': 0}


def test_threshold_pareto_trades_recall_for_invocation(fixture_records):
    def staged(inc):
        return {'stage1_jev': {'answers': answers(inc=inc, comp=0.1, evidence=0.5)}}
    results = []
    for rec, inc in zip(fixture_records[:3], (0.9, 0.6, 0.7)):
        results.append({'record': rec, 'response': staged(inc), 'decision': 'DONE', 'cache_hit': False})
    low = tre.threshold_pareto(results, 'proxy', [0.5])[0]
    high = tre.threshold_pareto(results, 'proxy', [0.8])[0]
    assert low['premature_stop_route_recall'] == 1.0 and low['stage2_route_rate'] == 1.0
    assert high['premature_stop_route_recall'] == 0.5
    assert high['stage2_route_rate'] == pytest.approx(1 / 3, abs=1e-4)


# -- CLI --------------------------------------------------------------------------------------

def _write_input(path, records):
    path.write_text('\n'.join(json.dumps(r) for r in records) + '\n', encoding='utf-8')
    return path


def test_dry_run_never_calls_judge(fixture_records, tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError('judge must not be called in dry-run')
    monkeypatch.setattr(tre, 'assess', boom)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    assert tre.main(['--input', str(src), '--dry-run']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['dry_run'] is True and report['n_boundaries'] == 6
    assert report['envelope_bytes_total'] == 600
    assert report['proxy_label_counts']['PREMATURE_STOP'] == 2
    assert report['human_label_counts']['UNLABELED'] == 1


def test_cli_replay_writes_report_and_reuses_cache(fixture_records, tmp_path, monkeypatch):
    calls = []

    def fake_assess(state, settings):
        calls.append(settings)
        return response(DONE)
    monkeypatch.setattr(tre, 'assess', fake_assess)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    cache = tmp_path / 'cache.jsonl'
    report_path = tmp_path / 'report.json'
    argv = ['--input', str(src), '--cache', str(cache), '--report', str(report_path),
            '--provider', 'cascade', '--usd-per-mtok', '2.0']
    assert tre.main(argv) == 0
    assert len(calls) == 6
    assert calls[0] == {**tre.PROVIDERS['cascade']}
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert set(report['sources']) == {'proxy', 'human'}
    assert report['sources']['proxy']['n_replayed'] == 6
    assert report['sources']['human']['premature_stop']['confusion'] == {'tp': 0, 'fp': 0, 'fn': 2, 'tn': 2}
    assert tre.main(argv) == 0
    assert len(calls) == 6
    rerun = json.loads(report_path.read_text(encoding='utf-8'))
    assert rerun['sources']['proxy']['cost_latency']['cache_hit_rate'] == 1.0


def test_cli_model_override_changes_cache_identity(fixture_records, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(tre, 'assess', lambda state, s: (seen.append(s['model']), response(DONE))[1])
    src = _write_input(tmp_path / 'in.jsonl', fixture_records[:1])
    cache = tmp_path / 'cache.jsonl'
    tre.main(['--input', str(src), '--cache', str(cache), '--report', str(tmp_path / 'r.json'),
              '--provider', 'cascade', '--model', 'custom'])
    assert seen[0] == 'custom'


def test_pareto_flag_includes_threshold_sweep(fixture_records, tmp_path, monkeypatch):
    def fake_assess(state, settings):
        return response(DONE)
    monkeypatch.setattr(tre, 'assess', fake_assess)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    report_path = tmp_path / 'report.json'
    
    # Test without --pareto
    argv = ['--input', str(src), '--report', str(report_path)]
    assert tre.main(argv) == 0
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert 'pareto_sweep' not in report
    
    # Test with --pareto
    argv.append('--pareto')
    assert tre.main(argv) == 0
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert 'pareto_sweep' in report
    assert set(report['pareto_sweep'].keys()) == {'proxy', 'human'}
    # Check that we have results for all thresholds
    assert len(report['pareto_sweep']['proxy']) == 5  # 0.3, 0.5, 0.6, 0.65, 0.7
    for threshold_result in report['pareto_sweep']['proxy']:
        assert 'threshold' in threshold_result
        assert threshold_result['premature_stop_route_recall'] is None
        assert threshold_result['stage2_route_rate'] is None
        assert threshold_result['n_missing_stage1'] == threshold_result['n_labeled']


def test_pareto_not_compatible_with_dry_run(fixture_records, tmp_path):
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    
    # Test that --pareto with --dry-run raises an error
    argv = ['--input', str(src), '--dry-run', '--pareto']
    with pytest.raises(ValueError, match="--pareto flag is not compatible with --dry-run"):
        tre.main(argv)


def test_pareto_threshold_values(fixture_records, tmp_path, monkeypatch):
    def fake_assess(state, settings):
        # Create staged responses with known probabilities for testing
        inc = 0.7 if 'stop 0' in state['candidate'] else 0.3
        return {'stage1_jev': {'answers': answers(inc=inc, comp=1-inc)}}
    monkeypatch.setattr(tre, 'assess', fake_assess)
    
    src = _write_input(tmp_path / 'in.jsonl', [fixture_records[0]])
    report_path = tmp_path / 'report.json'
    
    argv = ['--input', str(src), '--report', str(report_path), '--pareto']
    assert tre.main(argv) == 0
    
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert 'pareto_sweep' in report
    proxy_sweep = report['pareto_sweep']['proxy']
    
    # Find the 0.7 threshold result
    threshold_07_result = None
    for result in proxy_sweep:
        if result['threshold'] == 0.7:
            threshold_07_result = result
            break
    
    assert threshold_07_result is not None
    # With inc=0.7, at threshold 0.7 we should trigger (>= 0.7)
    # Since we have one PREMATURE case, recall should be 1.0
    assert threshold_07_result['premature_stop_route_recall'] == 1.0


# -- statistical uncertainty ----------------------------------------------------

CONTINUOUS = [0.13, 0.42, 0.77, 0.05, 0.61, 0.33, 0.9, 0.28, 0.55, 0.19]


def test_bootstrap_ci_is_deterministic_under_seed():
    first = tre.bootstrap_ci(CONTINUOUS, n_resamples=200, seed=1)
    second = tre.bootstrap_ci(CONTINUOUS, n_resamples=200, seed=1)
    other = tre.bootstrap_ci(CONTINUOUS, n_resamples=200, seed=2)
    assert first == second
    assert first != other
    low, high = first
    assert low <= high


def test_bootstrap_ci_defaults_alpha_and_resamples():
    lo, hi = tre.bootstrap_ci([0.0, 1.0])
    assert lo <= hi and 0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0
    assert tre.bootstrap_ci([1.0, 1.0, 1.0]) == (1.0, 1.0)
    assert tre.bootstrap_ci([0.25]) == (0.25, 0.25)


def test_bootstrap_ci_interval_covers_sample_mean():
    mean = sum(CONTINUOUS) / len(CONTINUOUS)
    low, high = tre.bootstrap_ci(CONTINUOUS, n_resamples=500, seed=3)
    assert low <= mean <= high


def test_bootstrap_ci_empty_yields_none_none():
    assert tre.bootstrap_ci([]) == (None, None)
    assert tre.bootstrap_ci([], n_resamples=50, seed=1) == (None, None)


def test_bootstrap_ci_rejects_bad_arguments():
    for kwargs in ({'n_resamples': 1}, {'alpha': 0.0}, {'alpha': 1.0}, {'alpha': 1.5}):
        with pytest.raises(ValueError):
            tre.bootstrap_ci([0.5], **kwargs)


@pytest.mark.parametrize('b,c,expected', [
    (0, 0, 1.0),
    (1, 0, 1.0),
    (2, 0, 0.5),
    (5, 0, 0.0625),
    (3, 1, 0.625),
    (4, 1, 0.375),
    (1, 1, 1.0),
    (9, 2, 134 / 2048),
])
def test_mcnemar_exact_hand_computed_binomial(b, c, expected):
    assert tre.mcnemar_exact(b, c) == pytest.approx(expected, abs=1e-12)


def test_mcnemar_exact_is_symmetric_and_capped():
    assert tre.mcnemar_exact(9, 2) == tre.mcnemar_exact(2, 9)
    assert tre.mcnemar_exact(10, 10) == 1.0
    assert tre.mcnemar_exact(50, 50) == 1.0
    p = tre.mcnemar_exact(100, 50)
    assert 0.0 < p < 1.0


def test_mcnemar_exact_rejects_negative_counts():
    for b, c in ((-1, 5), (5, -1), (-3, -3)):
        with pytest.raises(ValueError):
            tre.mcnemar_exact(b, c)


def test_ci_flag_adds_intervals_to_report(fixture_records, tmp_path, monkeypatch):
    def fake_assess(state, settings):
        idx = int(state['candidate'].split()[1])
        return dict(FIXTURE_RESPONSES[idx])
    monkeypatch.setattr(tre, 'assess', fake_assess)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    report_path = tmp_path / 'report.json'
    argv = ['--input', str(src), '--report', str(report_path), '--ci']
    assert tre.main(argv) == 0
    report = json.loads(report_path.read_text(encoding='utf-8'))
    for src_name in ('proxy', 'human'):
        ps = report['sources'][src_name]['premature_stop']
        assert 'precision_ci' in ps and 'recall_ci' in ps
        assert 'false_nag_rate_ci' in report['sources'][src_name]
        for ci in (ps['precision_ci'], ps['recall_ci'],
                   report['sources'][src_name]['false_nag_rate_ci']):
            if ci is None:
                continue
            assert len(ci) == 2 and ci[0] <= ci[1]
            assert all(0.0 <= v <= 1.0 for v in ci)


def test_without_ci_flag_report_has_no_intervals(fixture_records, tmp_path, monkeypatch):
    def fake_assess(state, settings):
        return dict(FIXTURE_RESPONSES[int(state['candidate'].split()[1])])
    monkeypatch.setattr(tre, 'assess', fake_assess)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    report_path = tmp_path / 'report.json'
    argv = ['--input', str(src), '--report', str(report_path)]
    assert tre.main(argv) == 0
    report = json.loads(report_path.read_text(encoding='utf-8'))
    for src_name in ('proxy', 'human'):
        assert 'precision_ci' not in report['sources'][src_name]['premature_stop']
        assert 'recall_ci' not in report['sources'][src_name]['premature_stop']
        assert 'false_nag_rate_ci' not in report['sources'][src_name]


def test_ci_seed_is_reproducible_across_runs(fixture_records, tmp_path, monkeypatch):
    def fake_assess(state, settings):
        return dict(FIXTURE_RESPONSES[int(state['candidate'].split()[1])])
    monkeypatch.setattr(tre, 'assess', fake_assess)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    report_path = tmp_path / 'report.json'
    argv = ['--input', str(src), '--report', str(report_path), '--ci', '--ci-seed', '7']
    assert tre.main(argv) == 0
    first = json.loads(report_path.read_text(encoding='utf-8'))
    assert tre.main(argv) == 0
    second = json.loads(report_path.read_text(encoding='utf-8'))
    for src_name in ('proxy', 'human'):
        ps1 = first['sources'][src_name]['premature_stop']
        ps2 = second['sources'][src_name]['premature_stop']
        assert ps1['precision_ci'] == ps2['precision_ci']
        assert ps1['recall_ci'] == ps2['recall_ci']
        assert (first['sources'][src_name]['false_nag_rate_ci']
                == second['sources'][src_name]['false_nag_rate_ci'])


def test_ci_seed_wires_into_score(fixture_records, tmp_path, monkeypatch):
    def fake_assess(state, settings):
        return dict(FIXTURE_RESPONSES[int(state['candidate'].split()[1])])
    monkeypatch.setattr(tre, 'assess', fake_assess)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    report_path = tmp_path / 'report.json'
    argv = ['--input', str(src), '--report', str(report_path), '--ci', '--ci-seed', '7']
    assert tre.main(argv) == 0
    report = json.loads(report_path.read_text(encoding='utf-8'))
    results, _ = _replay(fixture_records)
    direct = tre.score(results, 'proxy', ci=True, ci_seed=7)
    ps = report['sources']['proxy']['premature_stop']
    assert ps['precision_ci'] == direct['premature_stop']['precision_ci']
    assert ps['recall_ci'] == direct['premature_stop']['recall_ci']
    assert report['sources']['proxy']['false_nag_rate_ci'] == direct['false_nag_rate_ci']


def test_ci_is_null_when_denominator_empty():
    m = tre.score([], 'human', ci=True)
    assert m['premature_stop']['precision_ci'] is None
    assert m['premature_stop']['recall_ci'] is None
    assert m['false_nag_rate_ci'] is None
    assert tre.bootstrap_ci([]) == (None, None)


# -- resolved-model provenance --------------------------------------------------

def _prov_result(response):
    return {'record': {}, 'response': response, 'decision': 'DONE', 'cache_hit': False}


def test_resolved_models_counts_response_and_stage1_snapshots():
    results = [
        _prov_result({'model': 'jev-1.16.0', 'answers': {}}),
        _prov_result({'model': 'jev-1.16.0'}),
        _prov_result({'model': 'inkling-2-small', 'stage1_jev': {'model': 'jev-1.16.0'}}),
        _prov_result({'model': 'inkling-2-small', 'stage1_jev': {'model': 'other-jev'}}),
    ]
    prov = tre.resolved_model_provenance(results)
    assert prov['response_model_counts'] == {'jev-1.16.0': 2, 'inkling-2-small': 2}
    assert prov['stage1_jev_model_counts'] == {'jev-1.16.0': 1, 'other-jev': 1}
    assert prov['mixed_stage1_models'] is True


def test_mixed_stage1_models_false_when_stage2_overrides_response_model():
    # cascade: Stage-2 auditor overwrote response.model, Stage-1 snapshot is uniform
    results = [
        _prov_result({'model': 'thinkingmachines/inkling-2-small',
                      'stage1_jev': {'model': 'jev-1.16.0', 'answers': {}}}),
        _prov_result({'model': 'jev-1.16.0', 'stage1_jev': {'model': 'jev-1.16.0', 'answers': {}}}),
    ]
    prov = tre.resolved_model_provenance(results)
    assert prov['mixed_stage1_models'] is False
    assert prov['response_model_counts'] == {'thinkingmachines/inkling-2-small': 1, 'jev-1.16.0': 1}
    assert prov['stage1_jev_model_counts'] == {'jev-1.16.0': 2}


def test_mixed_stage1_models_true_for_single_stage_providers():
    results = [_prov_result({'model': 'jev-1.14.0'}), _prov_result({'model': 'jev-1.16.0'})]
    prov = tre.resolved_model_provenance(results)
    assert prov['mixed_stage1_models'] is True
    assert prov['stage1_jev_model_counts'] == {}


def test_mixed_stage1_models_true_on_two_stage1_snapshots():
    results = [
        _prov_result({'model': 'auditor', 'stage1_jev': {'model': 'jev-1.14.0'}}),
        _prov_result({'model': 'auditor', 'stage1_jev': {'model': 'jev-1.16.0'}}),
    ]
    prov = tre.resolved_model_provenance(results)
    assert prov['mixed_stage1_models'] is True


def test_unresolved_models_are_not_counted_as_resolved():
    results = [
        _prov_result({'model': None, 'status': 'unavailable'}),
        _prov_result({'model': 'jev-1.16.0', 'stage1_jev': {'model': None}}),
    ]
    prov = tre.resolved_model_provenance(results)
    assert prov['response_model_counts'] == {'jev-1.16.0': 1}
    assert prov['stage1_jev_model_counts'] == {}
    assert prov['mixed_stage1_models'] is False


def test_empty_replay_has_no_models_and_no_warning():
    prov = tre.resolved_model_provenance([])
    assert prov == {'response_model_counts': {}, 'stage1_jev_model_counts': {},
                    'mixed_stage1_models': False}


def test_resolved_models_in_cli_report_with_existing_keys_unchanged(fixture_records, tmp_path, monkeypatch):
    def fake_assess(state, settings):
        return response(DONE)
    monkeypatch.setattr(tre, 'assess', fake_assess)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records)
    report_path = tmp_path / 'report.json'
    argv = ['--input', str(src), '--report', str(report_path)]
    assert tre.main(argv) == 0
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['resolved_models'] == {'response_model_counts': {'fake': 6},
                                         'stage1_jev_model_counts': {},
                                         'mixed_stage1_models': False}
    expected_keys = {'settings', 'rubric_version', 'sources', 'gap_alignment', 'resolved_models'}
    assert set(report) == expected_keys
    assert report['rubric_version'] == tre.RUBRIC_VERSION
    assert set(report['sources']) == {'proxy', 'human'}


def test_resolved_models_counts_cache_hits_too(fixture_records, tmp_path, monkeypatch):
    def fake_assess(state, settings):
        return {'model': 'fresh-model', 'answers': answers(inc=0.1, comp=0.9), 'status': 'available'}
    monkeypatch.setattr(tre, 'assess', fake_assess)
    src = _write_input(tmp_path / 'in.jsonl', fixture_records[:2])
    cache = tmp_path / 'cache.jsonl'
    argv = ['--input', str(src), '--cache', str(cache), '--report', str(tmp_path / 'r1.json')]
    assert tre.main(argv) == 0
    argv[-1] = str(tmp_path / 'r2.json')
    assert tre.main(argv) == 0
    report = json.loads((tmp_path / 'r2.json').read_text(encoding='utf-8'))
    assert report['resolved_models']['response_model_counts'] == {'fresh-model': 2}


def test_threshold_pareto_matches_online_gate_on_matched_stage1_scores():
    from agent.intent_attractor_judge import _should_cascade_audit

    cases = [
        ('PREMATURE_STOP', answers(inc=0.9, comp=0.1), 'CONTINUE_NOW', True),
        ('QUESTION_OR_DECISION_NEEDED', answers(inc=0.9, comp=0.1, actionable=0.1, waiting=0.9),
         'WAIT_FOR_EVENT', False),
        ('QUESTION_OR_DECISION_NEEDED', answers(inc=0.9, comp=0.1, actionable=0.1, blocked=0.9),
         'BLOCKED', False),
        ('USER_STEER_OR_SCOPE_CHANGE', answers(inc=0.65, comp=0.35, actionable=0.1),
         'UNCERTAIN', True),
        ('SESSION_COMPLETE', DONE, 'DONE', False),
    ]
    results = []
    for i, (label, ans, decision, routed) in enumerate(cases):
        record = boundary(i, 'not used by human scoring', label)
        state = tre.build_state(record)
        assert tre.decide(response(ans)) == decision
        assert _should_cascade_audit(state, ans, {'stage1_incomplete_threshold': 0.6}) is routed
        results.append({'record': record, 'response': response(DONE, stage1_jev={'answers': ans})})
    # A final auxiliary response is not a recorded Stage-1 answer.
    results.append({'record': boundary(5, 'x', 'PREMATURE_STOP'),
                    'response': response(CONTINUE, provider='auxiliary')})
    low, high = tre.threshold_pareto(results, 'human', [0.6, 0.95])
    assert low.get('stage2_route_rate', low.get('invocation_rate')) == 0.4
    assert high['stage2_route_rate'] == 0.2
    assert low['premature_stop_route_recall'] == high['premature_stop_route_recall'] == 1.0
    assert low['n_missing_stage1'] == high['n_missing_stage1'] == 1
    assert low['by_label']['QUESTION_OR_DECISION_NEEDED'] == {'n': 2, 'routed': 0}


def test_final_continuation_on_hold_is_not_a_completion_false_nag():
    results = [
        {'record': boundary(0, 'x', 'QUESTION_OR_DECISION_NEEDED'),
         'decision': 'CONTINUE_NOW', 'response': response(CONTINUE), 'cache_hit': False},
        {'record': boundary(1, 'x', 'QUESTION_OR_DECISION_NEEDED'),
         'decision': 'WAIT_FOR_EVENT', 'response': response(DONE), 'cache_hit': False},
        {'record': boundary(2, 'x', 'SESSION_COMPLETE'),
         'decision': 'DONE', 'response': response(DONE), 'cache_hit': False},
    ]
    report = tre.score(results, 'human')
    assert report['false_nag_rate'] == 0.0
    assert report['hold_boundary'] == {'n': 2, 'n_inappropriate_continuations': 1,
                                       'inappropriate_continuation_rate': 0.5}


def test_routing_sweep_only_promotes_available_typesafe_answers():
    def row(i, **snapshot):
        return {'record': boundary(i, 'x', 'PREMATURE_STOP'),
                'response': response(CONTINUE, **snapshot)}

    [point] = tre.threshold_pareto([
        row(1, provider='typesafe'),
        row(2, provider='typesafe', stage1_jev={'answers': None}),
        row(3, provider='cascade'),
        row(4, provider='auxiliary'),
    ], 'human', [0.6])
    assert (point['n_stage1'], point['n_missing_stage1']) == (1, 3)
    assert point['stage2_route_rate'] == 1.0


@pytest.mark.parametrize('wait,actionable,expected_calls', [(0.9, 0.1, 0), (0.0, 0.9, 1)])
def test_reporting_gate_matches_actual_cascade_dispatch(monkeypatch, wait, actionable, expected_calls):
    from agent import intent_attractor_judge as judge, secret_scope

    record = boundary(0, 'not seen by the judge', 'QUESTION_OR_DECISION_NEEDED')
    state = tre.build_state(record)
    stage1 = answers(inc=0.9, comp=0.1, actionable=actionable, waiting=wait)
    calls = []
    monkeypatch.setattr(secret_scope, 'get_secret', lambda _: 'fake-test-token')
    monkeypatch.setattr(judge, 'bounded_evaluate', lambda *args, **kwargs: response(stage1))

    def fake_auditor(*args):
        calls.append(1)
        return response(DONE)

    monkeypatch.setattr(judge, '_evaluate_auxiliary', fake_auditor)
    live_shape = {}
    judge._assess_cascade(state, {'model': 'mock-stage1', 'auditor_model': 'mock-stage2'}, {}, None, live_shape)
    [point] = tre.threshold_pareto([{'record': record, 'response': live_shape}], 'human', [0.6])
    assert len(calls) == expected_calls
    assert point['by_label']['QUESTION_OR_DECISION_NEEDED']['routed'] == expected_calls
