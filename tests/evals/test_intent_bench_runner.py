"""Offline unit tests for evals.intent_bench.runner configuration."""
from __future__ import annotations

from evals.intent_bench.runner import DEFAULT_JUDGE_MODEL, arm_config


def test_arm_config_respects_auditor_model_override() -> None:
    cfg_cascade = arm_config('D-cascade', DEFAULT_JUDGE_MODEL, auditor_model='mistralai/mistral-5-nano')
    assert cfg_cascade['provider'] == 'cascade'
    assert cfg_cascade['model'] == DEFAULT_JUDGE_MODEL
    assert cfg_cascade['auditor_model'] == 'mistralai/mistral-5-nano'

    cfg_aux = arm_config('D-aux', DEFAULT_JUDGE_MODEL, auditor_model='mistralai/mistral-5-nano')
    assert cfg_aux['provider'] == 'auxiliary'
    assert cfg_aux['model'] == 'mistralai/mistral-5-nano'
