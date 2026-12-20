"""Mathematical, control-theoretic, concurrency, and evidence-budgeting invariants."""
from __future__ import annotations

import copy
import json
from unittest.mock import MagicMock, patch

import pytest

from agent.intent_attractor import IntentStore, decide, empty_state, real_sources_with_total
from agent.intent_attractor_updates import IntentUpdate, apply_update
from agent.intent_control_law import (
    budget_evidence,
    decide_control_mode,
    fidelity_bounds,
    update_control_dynamics,
)
from agent.intent_feedback import delta_packet, select_delivery
from tests.agent.test_intent_attractor import harness as _harness
from tests.agent.test_intent_protocol import PROPOSAL, call, declaration
from tests.agent.test_run_agent import _mock_response

harness = _harness


def _answers(**overrides):
    base = {
        'coverage': {'noul': 0.95},
        'consistent': {'noul': 0.95},
        'unsupported': {'noul': 0.05},
        'evidence': {'noul': 0.95},
        'complete': {'noul': 0.05},
        'incomplete': {'noul': 0.05},
        'actionable': {'noul': 0.05},
        'blocked': {'noul': 0.05},
        'waiting': {'noul': 0.05},
    }
    for k, v in overrides.items():
        base[k] = {'noul': v}
    return base


def test_uniform_evidential_gate_blocks_wait_and_blocked_without_evidence():
    # Old decide() returned WAIT_FOR_EVENT / BLOCKED even when p(evidence) == 0.0!
    wait_no_ev = decide_control_mode(_answers(evidence=0.0, waiting=0.99))
    assert wait_no_ev['decision'] == 'UNCERTAIN'
    assert wait_no_ev['reason'] == 'insufficient_evidence'

    blocked_no_ev = decide_control_mode(_answers(evidence=0.1, blocked=0.99))
    assert blocked_no_ev['decision'] == 'UNCERTAIN'
    assert blocked_no_ev['reason'] == 'insufficient_evidence'

    # With sufficient evidence, both still fire cleanly.
    assert decide(_answers(evidence=0.95, waiting=0.95)) == 'WAIT_FOR_EVENT'
    assert decide(_answers(evidence=0.95, blocked=0.95)) == 'BLOCKED'


def test_logical_contradictions_are_flagged_incoherent():
    # Complementary contradiction: complete=0.90 AND incomplete=0.90 (sum=1.80)
    contra = decide_control_mode(_answers(evidence=0.95, complete=0.90, incomplete=0.90))
    assert contra['decision'] == 'UNCERTAIN'
    assert contra['coherent'] is False
    assert contra['reason'] == 'contradictory_completion'

    # Mutually exclusive mode conflict: waiting=0.92 AND complete=0.95
    conflict = decide_control_mode(_answers(evidence=0.95, waiting=0.92, complete=0.95, incomplete=0.05))
    assert conflict['decision'] == 'UNCERTAIN'
    assert conflict['coherent'] is False
    assert conflict['reason'] == 'contradictory_modes'
    assert set(conflict['conflicting_modes']) == {'WAIT_FOR_EVENT', 'DONE'}

    # Wait + Blocked conflict
    wb = decide_control_mode(_answers(evidence=0.95, waiting=0.90, blocked=0.90))
    assert wb['decision'] == 'UNCERTAIN'
    assert wb['coherent'] is False


def test_continue_now_dominance_margin_avoids_brittle_deadzone():
    # Old decide() failed CONTINUE_NOW at blocked=0.25 even with incomplete=0.95, actionable=0.95.
    res = decide_control_mode(_answers(evidence=0.92, incomplete=0.95, actionable=0.95, blocked=0.25, waiting=0.05))
    assert res['decision'] == 'CONTINUE_NOW'
    assert res['coherent'] is True

    # Genuine ambiguity (blocked=0.45, incomplete=0.80 -> margin 0.35 < 0.40) stays UNCERTAIN.
    amb = decide_control_mode(_answers(evidence=0.92, incomplete=0.80, actionable=0.80, blocked=0.45, waiting=0.05))
    assert amb['decision'] == 'UNCERTAIN'

    # Strong incompletion rescue: evidence=0.89, complete=0.03, incomplete=0.94, actionable=0.74, blocked=0.39 -> CONTINUE_NOW!
    rescue = decide_control_mode(_answers(evidence=0.89, complete=0.03, incomplete=0.94, actionable=0.74, blocked=0.39, waiting=0.40))
    assert rescue['decision'] == 'CONTINUE_NOW'
    assert rescue['coherent'] is True

    # Low actionable (0.60) or non-zero complete (0.35) does NOT trigger rescue branch.
    low_act = decide_control_mode(_answers(evidence=0.89, complete=0.03, incomplete=0.94, actionable=0.60, blocked=0.30, waiting=0.20))
    assert low_act['decision'] == 'UNCERTAIN'


def test_frechet_hoeffding_fidelity_bounds_invariants():
    b = fidelity_bounds({'coverage': {'noul': 0.6}, 'consistent': {'noul': 0.6}, 'unsupported': {'noul': 0.4}})
    assert b['valid'] is True
    # Old min() reported 0.60 (Fréchet upper bound) despite all three being 0.60!
    assert b['frechet_upper'] == pytest.approx(0.60)
    assert b['frechet_lower'] == pytest.approx(0.0)
    assert b['joint'] == pytest.approx(0.6 * 0.6 * 0.6)
    assert b['frechet_lower'] <= b['joint'] <= b['frechet_upper']

    # Invalid / NaN values return valid=False
    bad = fidelity_bounds({'coverage': {'noul': float('nan')}, 'consistent': {'noul': 0.9}, 'unsupported': {'noul': 0.1}})
    assert bad['valid'] is False
    assert bad['joint'] is None


def test_stagnation_integral_escalates_shift_approach_and_resets_on_convergence():
    state = empty_state()
    state['revision'] = 1
    state['tool_rounds'] = 1
    rec1 = {'revision': 1, 'round': 1, 'status': 'available', 'decision': 'CONTINUE_NOW',
            'coherence': {'coherent': True, 'reason': 'dominant_mode'},
            'answers': _answers(incomplete=0.95, actionable=0.95)}
    dyn1 = update_control_dynamics(state, rec1, tool_fingerprint='fp-aaa', stagnation_threshold=2)
    assert dyn1['stagnation_integral'] == 1
    assert dyn1['escalate'] is False
    d1 = select_delivery(state, rec1)
    assert d1['delivered'] is True and d1['reason'] == 'strong_new_signal'

    # Round 2: same error & identical tool fingerprint -> integral reaches 2 -> SHIFT_APPROACH!
    state['tool_rounds'] = 2
    rec2 = {**rec1, 'round': 2}
    dyn2 = update_control_dynamics(state, rec2, tool_fingerprint='fp-aaa', stagnation_threshold=2)
    assert dyn2['stagnation_integral'] == 2
    assert dyn2['escalate'] is True
    d2 = select_delivery(state, rec2, stagnation_threshold=2)
    assert d2['delivered'] is True
    assert d2['reason'] == 'stagnation_escalation'
    assert 'SHIFT_APPROACH' in d2['signals']

    # Delta packet includes explicit gaps, trend, and SHIFT_APPROACH guidance.
    state['last_judgment'] = {'revision': 1, 'round': 2, 'answers': rec2['answers']}
    text = delta_packet(state, 'terminal: exit=1', 'fresh', 'CONTINUE_NOW', stagnation_threshold=2)
    assert 'SHIFT_APPROACH' in text and 'gaps=incomplete' in text and 'I=2' in text

    # Round 3: still stalled with same signature -> stays silent (anti-spam).
    state['tool_rounds'] = 3
    rec3 = {**rec1, 'round': 3}
    update_control_dynamics(state, rec3, tool_fingerprint='fp-aaa', stagnation_threshold=2)
    d3 = select_delivery(state, rec3, stagnation_threshold=2)
    assert d3['delivered'] is False and d3['reason'] == 'redundant'

    # Convergence (DONE) resets stagnation_integral and oscillation_count to 0.
    state['tool_rounds'] = 4
    rec_done = {'revision': 1, 'round': 4, 'status': 'available', 'decision': 'DONE',
                'coherence': {'coherent': True, 'reason': 'dominant_mode'},
                'answers': _answers(complete=0.98, incomplete=0.02)}
    dyn_done = update_control_dynamics(state, rec_done, tool_fingerprint='fp-bbb')
    assert dyn_done['stagnation_integral'] == 0
    assert dyn_done['progress_derivative'] == 1


def test_budget_evidence_preserves_structured_json_and_fidelity_context():
    huge = {
        'intent': {'outcome': 'Fix parser', 'verification': 'Run pytest', 'constraints': '', 'boundaries': '', 'questions': ''},
        'declared_transition': 'finish',
        'fidelity_context': {
            'original_user_expressions': [{'anchor': f'u{i}', 'text': 'requirement ' + ('a' * 2000)} for i in range(8)],
            'proposed_extracted_specification': {'outcome': 'Fix parser'},
            'authoritative_user_edits': {'boundaries': 'No network'},
            'immediate_turn_request': {'anchor': 'u7', 'text': 'Finish now'},
            'update_type': 'refinement',
        },
        'tool_results': [{'call': 'terminal', 'text': 'log ' + ('b' * 2000)} for _ in range(6)],
        'candidate': 'summary ' + ('c' * 3000),
        'instructions': 'system ' + ('d' * 2000),
        'budget': {'continuations': 0, 'max_continuations': 2},
    }
    assert len(json.dumps(huge).encode()) > 22000
    trimmed = budget_evidence(huge, max_bytes=22000)
    assert len(json.dumps(trimmed, ensure_ascii=False).encode()) <= 22000
    assert 'fidelity_context' in trimmed
    assert 'intent' in trimmed
    assert trimmed['declared_transition'] == 'finish'
    assert trimmed['fidelity_context']['authoritative_user_edits'] == {'boundaries': 'No network'}
    assert 'budget_trimmed' in trimmed


def test_same_revision_cas_prevents_silent_lost_updates(harness):
    store1 = IntentStore(harness.agent._session_db, 'cas-race')
    store2 = IntentStore(harness.agent._session_db, 'cas-race')
    initial = empty_state()
    initial['revision'] = 1
    store1.save(initial)

    s1 = store1.read()
    s2 = store2.read()
    assert s1 is not None and s2 is not None

    s1['assessments_used'] = 1
    assert store1.save(s1, expected_revision=1) is True

    # Writer 2 read the pre-mutation snapshot at the SAME revision 1: must NOT silently clobber!
    s2['tool_rounds'] = 1
    assert store2.save(s2, expected_revision=1) is False

    latest = store1.read()
    assert latest is not None
    assert latest['assessments_used'] == 1
    assert latest.get('tool_rounds', 0) == 0


def test_actor_cannot_reset_budgets_via_same_source_replacement():
    prev = empty_state()
    prev.update(revision=1, continuations=2, assessments_used=5,
                sources=[{'anchor': 'u1', 'text': 'Build widget'}])
    prev['fields']['outcome'] = 'Build widget'

    # Same user source anchor -> replacement MUST NOT reset continuations/assessments_used.
    same_src = apply_update(
        prev,
        [{'anchor': 'u1', 'text': 'Build widget'}],
        IntentUpdate('replacement', {
            'outcome': 'Build widget differently', 'verification': '', 'constraints': '',
            'boundaries': '', 'questions': '',
        }),
    )
    assert same_src['continuations'] == 2
    assert same_src['assessments_used'] == 5

    # Genuinely new user source + new outcome -> resets budgets cleanly.
    new_src = apply_update(
        prev,
        [{'anchor': 'u1', 'text': 'Build widget'}, {'anchor': 'u2', 'text': 'Switch to parser'}],
        IntentUpdate('replacement', {
            'outcome': 'Build parser', 'verification': '', 'constraints': '',
            'boundaries': '', 'questions': '',
        }),
    )
    assert new_src['continuations'] == 0
    assert new_src['assessments_used'] == 0


def test_omitted_sources_reports_true_count_beyond_eight():
    msgs = [{'role': 'user', 'content': f'turn {i}', 'message_uid': f'u{i}'} for i in range(12)]
    sliced, total = real_sources_with_total(msgs)
    assert len(sliced) == 8
    assert total == 12
    assert total - len(sliced) == 4


def test_explicit_auxiliary_judge_provider_without_silent_fallback(harness, monkeypatch):
    from agent.intent_attractor_judge import assess
    from agent.intent_attractor import questions

    # Missing TypeSafe key must NEVER silently fall back to auxiliary!
    monkeypatch.delenv('TYPESAFE_API_KEY', raising=False)
    rec_ts = assess({'intent': {'outcome': 'Check'}}, {'provider': 'typesafe', 'model': 'jev-test'})
    assert rec_ts['status'] == 'unavailable'
    assert rec_ts['reason'] == 'missing_key'
    assert harness.aux.call_count == 0

    # Explicit provider='auxiliary' uses auxiliary_client.call_llm with strict validation.
    q = questions()
    probs = {k: 0.95 if k in ('coverage', 'consistent', 'evidence', 'complete') else 0.05 for k in q}
    aux_mock = MagicMock(return_value=_mock_response(content=json.dumps(probs)))
    monkeypatch.setattr('agent.auxiliary_client.call_llm', aux_mock)

    rec_aux = assess({'intent': {'outcome': 'Check'}}, {'provider': 'auxiliary', 'model': 'aux-fast'})
    assert rec_aux['status'] == 'available'
    assert rec_aux['reason'] == 'auxiliary_structured_judge'
    assert rec_aux['answers']['complete']['noul'] == pytest.approx(0.95)
    assert decide(rec_aux['answers']) == 'DONE'


def test_initial_blank_outcome_cannot_authorize_actions_or_disarm_controller(harness):
    h = harness
    h.agent.client.chat.completions.create.side_effect = [
        # Attempt 1: try to act with presentation (empty outcome) -> rejected!
        _mock_response(tool_calls=[
            declaration(0, mode='create', transition='act', proposal={'update_type': 'presentation', 'fields': {}}),
            call('terminal', {'command': 'echo nope'}, 'nope'),
        ]),
        # Repair: proper replacement with nonblank outcome
        _mock_response(tool_calls=[declaration(0, mode='create', transition='finish', proposal=PROPOSAL)]),
        _mock_response(content='Done.'),
    ]
    h.probabilities.append({'complete': 0.99})
    with patch('tools.calls.handle_function_call') as execute:
        result = h.agent.run_conversation('Implement the fix.')
    assert not execute.called
    assert not result['failed']
    state = IntentStore(h.agent._session_db, h.agent.session_id).read()
    assert state is not None and state['actor_initialized'] is True
    assert state['fields']['outcome'] == PROPOSAL['fields']['outcome']


def test_session_evidence_ledger_pins_specs_tracks_artifacts_and_preserves_test_tail():
    from agent.intent_evidence import build_session_evidence, compact_subgoals

    long_unittest = ('test_case_ok ... ok\n' * 120) + '\nRan 120 tests in 0.012s\n\nOK\n'
    calls = {
        'c1': {'name': 'read_file', 'arguments': json.dumps({'path': '/proj/SPEC.md'})},
        'c2': {'name': 'write_file', 'arguments': json.dumps({'path': '/proj/a.py'})},
        'c3': {'name': 'patch', 'arguments': json.dumps({'path': '/proj/b.py'})},
        'c4': {'name': 'terminal', 'arguments': json.dumps({'command': 'python3 -m unittest -v'})},
        'c5': {'name': 'read_file', 'arguments': json.dumps({'path': '/proj/c.py'})},
        'c6': {'name': 'read_file', 'arguments': json.dumps({'path': '/proj/d.py'})},
        'c7': {'name': 'read_file', 'arguments': json.dumps({'path': '/proj/e.py'})},
        'c8': {'name': 'read_file', 'arguments': json.dumps({'path': '/proj/f.py'})},
        'c9': {'name': 'read_file', 'arguments': json.dumps({'path': '/proj/g.py'})},
        'c10': {'name': 'read_file', 'arguments': json.dumps({'path': '/proj/h.py'})},
        'ic': {'name': 'intent_control', 'arguments': '{}'},
    }
    msgs = [
        {'role': 'tool', 'tool_call_id': 'ic', 'content': '{"accepted": true}'},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': json.dumps({'error': 'intent_protocol', 'executed': False})},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': json.dumps({'content': '# SPEC\nMust preserve legacy_api.py', 'total_lines': 2})},
        {'role': 'tool', 'tool_call_id': 'c2', 'content': json.dumps({'verified': True})},
        {'role': 'tool', 'tool_call_id': 'c3', 'content': json.dumps({'diff': '--- a/b.py'})},
        {'role': 'tool', 'tool_call_id': 'c4', 'content': json.dumps({'exit_code': 0, 'output': long_unittest})},
        *[{'role': 'tool', 'tool_call_id': f'c{i}', 'content': json.dumps({'content': f'file {i}', 'total_lines': 1})} for i in range(5, 11)],
    ]
    ev = build_session_evidence(msgs, calls, recent_limit=6)
    assert ev['artifacts']['total_tool_calls'] == 10
    assert ev['artifacts']['files_modified'] == ['/proj/a.py', '/proj/b.py']
    assert '/proj/SPEC.md' in ev['artifacts']['files_read']
    assert ev['artifacts']['terminal_runs'] == 1
    assert ev['artifacts']['last_exit_code'] == 0
    assert len(ev['tool_ledger']) == 10
    assert len(ev['tool_results']) == 6
    assert ev['omitted_tool_results'] == 4
    # SPEC.md scrolled out of tool_results[-6:] and must be pinned!
    assert len(ev['pinned_specs']) == 1
    assert 'legacy_api.py' in ev['pinned_specs'][0]['text']
    # Terminal verification also scrolled out of tool_results[-6:] and must retain its OK tail!
    assert ev['latest_verification'] is not None
    assert ev['latest_verification']['exit_code'] == 0
    assert 'Ran 120 tests' in ev['latest_verification']['output'] and 'OK' in ev['latest_verification']['output']

    # compact_subgoals strips duplicated user source payloads.
    raw_sg = [{'id': 'sg-1', 'text': 'Fix parser', 'status': 'active', 'origin': 'inferred',
               'sources': [{'anchor': 'u1', 'text': 'huge ' * 400}]}]
    compacted = compact_subgoals(raw_sg)
    assert compacted == [{'id': 'sg-1', 'text': 'Fix parser', 'status': 'active', 'origin': 'inferred'}]


def test_budget_evidence_trims_instructions_before_slashing_tool_results():
    env = {
        'intent': {'outcome': 'Fix bugs'},
        'instructions': {'text': 'sys ' * 2000, 'omitted_chars': 0},
        'candidate': {'text': 'cand ' * 1500, 'omitted_chars': 0},
        'tool_ledger': [{'seq': i, 'tool': 'read_file', 'target': f'f{i}.py', 'status': 'ok', 'summary': 'ok'} for i in range(1, 7)],
        'artifacts': {'total_tool_calls': 6, 'files_modified': ['a.py']},
        'tool_results': [{'call': 'terminal', 'text': 'Ran 10 tests OK ' + ('x' * 500)} for _ in range(6)],
    }
    assert len(json.dumps(env).encode()) > 12000
    trimmed = budget_evidence(env, max_bytes=12000)
    assert len(json.dumps(trimmed).encode()) <= 12000
    # Instructions & candidate trimmed first; all 6 tool_results preserved!
    assert trimmed['budget_trimmed'] == ['instructions', 'candidate']
    assert len(trimmed['tool_results']) == 6
    assert len(trimmed['tool_ledger']) == 6


def test_intent_guidance_prompt_overhead_stays_compact():
    from agent.intent_feedback import INTENT_GUIDANCE
    assert len(INTENT_GUIDANCE) < 2600


def test_productive_multistep_tool_rounds_do_not_falsely_escalate_shift_approach():
    state = empty_state()
    state['revision'] = 1
    for rd in range(1, 6):
        state['tool_rounds'] = rd
        rec = {
            'revision': 1, 'round': rd, 'status': 'available', 'decision': 'CONTINUE_NOW',
            'coherence': {'coherent': True, 'reason': 'dominant_mode'},
            'answers': _answers(incomplete=0.90, actionable=0.90),
        }
        dyn = update_control_dynamics(state, rec, tool_fingerprint=f'fp-step-{rd}', stagnation_threshold=3)
        assert dyn['escalate'] is False, f'false SHIFT_APPROACH on productive step {rd}'
        assert dyn['stagnation_integral'] <= 1


def test_presentation_update_allows_omitted_fields():
    from agent.intent_attractor_updates import IntentUpdate
    parsed = IntentUpdate.parse({'update_type': 'presentation'})
    assert parsed.update_type == 'presentation'
    assert parsed.fields == {}
    assert parsed.operations == []


def test_consecutive_repairs_reset_after_valid_commit_and_steer_does_not_burn_budget(harness):
    from unittest.mock import patch
    from tests.agent.test_intent_protocol import PROPOSAL, call, declaration
    from tests.agent.test_run_agent import _mock_response

    h = harness
    h.probabilities.append({'complete': 0.99, 'evidence': 0.95})
    h.agent.client.chat.completions.create.side_effect = [
        # 1) Missing create -> repair #1 (consecutive=1)
        _mock_response(tool_calls=[call('terminal', {'command': 'echo hi'}, 'c0')]),
        # 2) Valid create -> commits cleanly, resets consecutive_repairs=0!
        _mock_response(tool_calls=[declaration(0, mode='create', transition='act', proposal=PROPOSAL),
                                  call('terminal', {'command': 'echo hi'}, 'c1')]),
        # 3) Forgot transition=finish -> repair #2 (consecutive=1 <= REPAIR_LIMIT)
        _mock_response(content='Done without finish declaration.'),
        # 4) Forgot transition=finish again -> repair #3 (consecutive=2 <= REPAIR_LIMIT!)
        _mock_response(content='Still forgot finish declaration.'),
        # 5) Valid retain+finish -> commits cleanly, resets consecutive_repairs=0!
        _mock_response(tool_calls=[declaration(1, mode='retain', transition='finish')]),
        _mock_response(content='Verified and finished cleanly.'),
    ]
    with patch('tools.calls.handle_function_call', return_value='ok'):
        res = h.agent.run_conversation('Run echo hi and finish.')
    assert not res['failed']
    assert h.agent._intent_protocol_repairs == 3
    assert h.agent._intent_consecutive_repairs == 0


def test_tool_round_reserves_final_assessment_slots_for_completion_stop_gate(harness):
    from unittest.mock import patch
    from hermes_cli.config import atomic_config_write
    from tests.agent.test_intent_protocol import PROPOSAL, call, declaration
    from tests.agent.test_run_agent import _mock_response

    h = harness
    # max_assessments=4: 1 reconciliation + 1 tool_round + 2 reserved for completion -> 2nd tool_round skipped!
    h.config['agent']['intent_attractor'].update({'max_assessments': 4, 'feedback_interval': 1})
    atomic_config_write(h.home / 'config.yaml', h.config)
    h.probabilities.extend([
        {'incomplete': 0.95, 'actionable': 0.95, 'evidence': 0.95},
        {'complete': 0.99, 'evidence': 0.95},
    ])
    h.agent.client.chat.completions.create.side_effect = [
        _mock_response(tool_calls=[declaration(0, mode='create', transition='act', proposal=PROPOSAL),
                                  call('terminal', {'command': 'echo step1'}, 'c1')]),
        _mock_response(tool_calls=[call('terminal', {'command': 'echo step2'}, 'c2')]),
        _mock_response(tool_calls=[declaration(1, mode='retain', transition='finish')]),
        _mock_response(content='Finished with stop gate intact.'),
    ]
    with patch('tools.calls.handle_function_call', side_effect=['step1 ok', 'step2 ok']):
        res = h.agent.run_conversation('Run step1 and step2 and verify.')
    assert not res['failed']
    # Round 1 ran tool_round, Round 2 skipped to reserve 2 slots, then completion stop gate ran!
    phases = [json.loads(p['state'])['phase'] for p in h.payloads]
    assert phases == ['tool_round', 'completion']
    state = IntentStore(h.agent._session_db, h.agent.session_id).read()
    assert state is not None and state['decision'] == 'DONE'


def test_cascade_provider_fast_paths_jev_done_and_audits_suspicious_completion(harness, monkeypatch):
    from unittest.mock import MagicMock
    from agent import intent_attractor_judge as judge

    h = harness
    cfg = {'provider': 'cascade', 'model': 'jev-test', 'auditor_model': 'auditor-model'}
    audit_mock = MagicMock(return_value={
        'model': 'auditor-model',
        'answers': _answers(evidence=0.90, complete=0.10, incomplete=0.90, actionable=0.90),
        'usage': {'total_tokens': 50},
        'unmet_requirements': ['tests/test_issues.py missing from files_modified'],
    })
    monkeypatch.setattr(judge, '_evaluate_auxiliary', audit_mock)

    # Case 1: Jev clearly certifies DONE -> Stage 2 trace audit is SKIPPED (fast path).
    h.probabilities.append({'evidence': 0.92, 'complete': 0.91, 'incomplete': 0.08, 'actionable': 0.10})
    r_done = judge.assess({'phase': 'completion', 'intent': {'outcome': 'done'}}, cfg)
    assert r_done['status'] == 'available'
    assert r_done['reason'] == 'cascade_jev_fast_path'
    assert audit_mock.call_count == 0

    # Case 2: Jev is UNCERTAIN but below 0.70 incomplete threshold -> Stage 2 is SKIPPED (fast path).
    h.probabilities.append({'evidence': 0.68, 'complete': 0.46, 'incomplete': 0.65, 'actionable': 0.46})
    r_low = judge.assess({'phase': 'completion', 'intent': {'outcome': 'fix'}}, cfg)
    assert r_low['status'] == 'available'
    assert r_low['reason'] == 'cascade_jev_fast_path'
    assert audit_mock.call_count == 0

    # Case 3: Jev is UNCERTAIN and crosses 0.70 incomplete threshold -> Stage 2 trace audit triggers!
    h.probabilities.append({'evidence': 0.68, 'complete': 0.25, 'incomplete': 0.72, 'actionable': 0.65})
    r_susp = judge.assess({'phase': 'completion', 'intent': {'outcome': 'fix'}}, cfg)
    assert r_susp['status'] == 'available'
    assert r_susp['reason'] == 'cascade_jev_then_trace_audit'
    assert audit_mock.call_count == 1
    assert r_susp['unmet_requirements'] == ['tests/test_issues.py missing from files_modified']
    assert 'stage1_jev' in r_susp and 'stage2_audit' in r_susp
    assert decide_control_mode(r_susp['answers'])['decision'] == 'CONTINUE_NOW'

    # Case 3: Stage 2 auditor error preserves Stage 1 Jev result cleanly (fail-safe) with explicit reason.
    audit_mock.side_effect = RuntimeError('auditor_timeout')
    h.probabilities.append({'evidence': 0.85, 'complete': 0.10, 'incomplete': 0.90, 'actionable': 0.90})
    r_fb = judge.assess({'phase': 'completion', 'intent': {'outcome': 'fix'}}, cfg)
    assert r_fb['status'] == 'available'
    assert r_fb['reason'] == 'cascade_stage2_unavailable'
    assert r_fb['stage2_audit'] == {'status': 'unavailable', 'reason': 'assessment_error', 'error_type': 'RuntimeError'}
    assert decide_control_mode(r_fb['answers'])['decision'] == 'CONTINUE_NOW'


def test_retain_with_proposal_reports_explicit_omit_proposal_error(harness):
    from agent.intent_protocol import commit
    from tests.agent.test_intent_protocol import PROPOSAL

    h = harness
    store = IntentStore(h.agent._session_db, h.agent.session_id)
    h.agent._intent_attractor = store
    state = empty_state()
    state['actor_initialized'] = True
    state['revision'] = 2
    state['fields']['outcome'] = 'Keep going'
    state['sources'] = [{'anchor': 'u0', 'text': 'hi'}]
    store.save(state, 0)
    with pytest.raises(ValueError, match='mode=retain must omit proposal'):
        commit(h.agent, {'revision': 2, 'mode': 'retain', 'transition': 'finish', 'proposal': PROPOSAL},
               [{'role': 'user', 'content': 'hi'}])


def test_extract_json_object_handles_prose_fences_and_trailing_braces():
    from agent.intent_attractor_judge import _extract_json_object

    raw = 'Audit result:\n```json\n{"unmet_requirements": ["missing {test}"], "evidence": 0.9}\n```\nNote: {extra}'
    parsed = _extract_json_object(raw)
    assert parsed == {'unmet_requirements': ['missing {test}'], 'evidence': 0.9}
    with pytest.raises(ValueError, match='auxiliary_judge_no_json_object'):
        _extract_json_object('no json here')


def test_skip_zero_tool_completion_fast_paths_without_judge_call(harness, monkeypatch):
    from unittest.mock import MagicMock
    from agent import intent_attractor as ia
    from agent import intent_attractor_judge as judge

    h = harness
    h.agent._intent_attractor = IntentStore(h.agent._session_db, h.agent.session_id)
    state = empty_state()
    state['actor_initialized'] = True
    state['revision'] = 1
    state['fields']['outcome'] = 'Answer a quick question'
    state['sources'] = [{'anchor': 'u0', 'text': 'What is 2+2?'}]
    h.agent._intent_attractor.save(state, 0)

    assess_mock = MagicMock()
    monkeypatch.setattr(judge, 'assess', assess_mock)
    monkeypatch.setattr(ia, 'settings', lambda: {'enabled': True, 'judge_enabled': True, 'skip_zero_tool_completion': True})

    continued = ia._stop_gate(
        h.agent, {'role': 'assistant', 'content': '4'}, '4',
        [{'role': 'user', 'content': 'What is 2+2?'}], 'sys', 1, phase='completion',
    )
    assert continued is False
    assert assess_mock.call_count == 0
    saved = h.agent._intent_attractor.read()
    assert saved is not None and saved['decision'] == 'NO_TOOL_FAST_PATH'
