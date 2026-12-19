"""Unit tests for evals.intent_bench.dispatch_worker helpers."""
from __future__ import annotations

from pathlib import Path

from evals.intent_bench.dispatch_worker import _estimate_cost_usd, _verify_env


def test_estimate_cost_free_tier_is_zero() -> None:
    assert _estimate_cost_usd(
        actor_model='prime-intellect/intellect-4:free',
        reported_cost=0.0,
        prompt_tokens=1_500_000,
        completion_tokens=20_000,
    ) == 0.0


def test_estimate_cost_paid_uses_reported_then_fallback() -> None:
    assert _estimate_cost_usd(
        actor_model='prime-intellect/intellect-4',
        reported_cost=0.0123456,
        prompt_tokens=1000,
        completion_tokens=1000,
    ) == 0.012346
    assert _estimate_cost_usd(
        actor_model='prime-intellect/intellect-4',
        reported_cost=0.0,
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
    ) == 0.6


def test_verify_env_strips_hermes_pythonpath_when_repo_has_venv(tmp_path: Path) -> None:
    (tmp_path / '.venv').mkdir()
    base = {
        'PATH': '/usr/bin',
        'PYTHONPATH': '/repo:/Users/u/.hermes/installs/abc/venv/lib/python3.14/site-packages',
        'VIRTUAL_ENV': '/Users/u/.hermes/installs/abc/venv',
    }
    env = _verify_env(tmp_path, base_env=base)
    assert 'PYTHONPATH' not in env
    assert 'VIRTUAL_ENV' not in env
    assert env['PATH'] == '/usr/bin'


def test_verify_env_preserves_pythonpath_without_local_venv(tmp_path: Path) -> None:
    base = {
        'PYTHONPATH': '/repo:/Users/u/.hermes/installs/abc/venv/lib/python3.14/site-packages',
    }
    env = _verify_env(tmp_path, base_env=base)
    assert env['PYTHONPATH'] == base['PYTHONPATH']
