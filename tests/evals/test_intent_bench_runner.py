"""Offline unit tests for evals.intent_bench.runner configuration, failure detection, and pricing."""
from __future__ import annotations

import pytest

from evals.intent_bench.runner import (
    DEFAULT_JUDGE_MODEL,
    _turn_failed,
    arm_config,
    compute_endpoint_costs,
    select_endpoint_pricing,
    select_lowest_reasoning_effort,
)


def test_arm_config_respects_auditor_model_override() -> None:
    cfg_cascade = arm_config('D-cascade', DEFAULT_JUDGE_MODEL, auditor_model='mistralai/mistral-5-nano')
    assert cfg_cascade['provider'] == 'cascade'
    assert cfg_cascade['model'] == DEFAULT_JUDGE_MODEL
    assert cfg_cascade['auditor_model'] == 'mistralai/mistral-5-nano'

    cfg_aux = arm_config('D-aux', DEFAULT_JUDGE_MODEL, auditor_model='mistralai/mistral-5-nano')
    assert cfg_aux['provider'] == 'auxiliary'
    assert cfg_aux['model'] == 'mistralai/mistral-5-nano'


def test_select_lowest_reasoning_effort_from_catalog() -> None:
    assert select_lowest_reasoning_effort({
        'reasoning': {'mandatory': True, 'supported_efforts': ['max', 'high', 'low']},
    }) == {'effort': 'low'}
    assert select_lowest_reasoning_effort({
        'reasoning': {'mandatory': False, 'supported_efforts': ['high', 'low', 'none']},
    }) == {'effort': 'none'}
    assert select_lowest_reasoning_effort({'supported_parameters': ['tools']}) is None


def test_turn_failed_detects_truncated_and_partial_exits() -> None:
    assert _turn_failed({'completed': True, 'final_response': 'ok'}) == (False, None)
    assert _turn_failed({'completed': False, 'partial': True, 'failure_reason': 'truncated'}) == (True, 'truncated')
    assert _turn_failed({'completed': False, 'partial': True}) == (True, 'partial')
    assert _turn_failed({'failed': True}) == (True, 'failed')
    assert _turn_failed({'completed': False}) == (True, 'incomplete')


def test_select_endpoint_pricing_and_regular_vs_billed_costs() -> None:
    endpoints = [
        {
            'provider_name': 'Mistral',
            'tag': 'mistral/contributor',
            'pricing': {'prompt': '0.000000042', 'completion': '0.00000012', 'input_cache_read': '0.000000005', 'discount': 0.5},
            'supported_parameters': ['tools', 'reasoning'],
        },
        {
            'provider_name': 'Mistral',
            'tag': 'mistral/zdr',
            'pricing': {'prompt': '0.0000000525', 'completion': '0.00000015', 'input_cache_read': '0.00000000625', 'discount': 0.5},
            'supported_parameters': ['tools', 'parallel_tool_calls', 'reasoning'],
        },
    ]
    ep = select_endpoint_pricing(endpoints)
    assert ep is not None
    assert ep['tag'] == 'mistral/zdr'
    assert ep['discount'] == 0.5
    assert ep['regular_per_token']['prompt'] == pytest.approx(0.000000105)
    assert ep['regular_per_token']['completion'] == pytest.approx(0.00000030)
    assert ep['regular_per_token']['input_cache_read'] == pytest.approx(0.0000000125)

    costs = compute_endpoint_costs(1_000_000, 100_000, 500_000, ep)
    # Regular cached: 0.5M * 0.105 + 0.5M * 0.0125 + 0.1M * 0.30 = 0.0525 + 0.00625 + 0.03 = 0.08875
    assert costs['regular_cached_usd'] == pytest.approx(0.08875)
    # Regular cold-start: 1.0M * 0.105 + 0.1M * 0.30 = 0.135
    assert costs['regular_cold_start_usd'] == pytest.approx(0.135)
    assert costs['billed_cached_usd'] == pytest.approx(0.044375)
    assert costs['billed_cold_start_usd'] == pytest.approx(0.0675)


def test_cold_openrouter_agent_forwards_explicit_reasoning_config(tmp_path, monkeypatch) -> None:
    from agent.chat_completion_helpers import build_api_kwargs
    from run_agent import AIAgent

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    agent = AIAgent(
        model='vendor-x/new-reasoning-model',
        provider='openrouter',
        api_key='sk-or-test',
        base_url='https://openrouter.ai/api/v1',
        quiet_mode=True,
        max_tokens=16384,
        reasoning_config={'effort': 'low'},
        skip_context_files=True,
        skip_memory=True,
        skip_background_review=True,
    )
    assert agent._supports_reasoning_extra_body() is True
    kwargs = build_api_kwargs(agent, [{'role': 'user', 'content': 'hi'}], [])
    extra = kwargs.get('extra_body') or {}
    assert (extra.get('reasoning') or {}).get('effort') == 'low'
