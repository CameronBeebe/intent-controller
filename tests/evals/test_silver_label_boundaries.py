"""Offline unit tests for evals.intent_bench.silver_label_boundaries and silver label integration."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.intent_bench.collect_dogfood_boundaries import split_summary, stratified_split
from evals.intent_bench.silver_label_boundaries import (
    DEFAULT_SILVER_MODEL,
    build_hindsight_payload,
    parse_silver_json,
    silver_cache_key,
    silver_label_records,
)
from evals.intent_bench.trace_replay_eval import JsonlCache, effective_label


def _rec(idx: int, *, task_id: str = 't1', stop: str = 'Done.', next_text: str | None = None,
         human_label: str | None = None) -> dict:
    return {
        'boundary_index': idx,
        'session_id': f's-{task_id}',
        'dogfood_task_id': task_id,
        'envelope_sha256': f'sha-{task_id}-{idx}',
        'envelope': {'artifacts': {'a.py': {}}, 'latest_verification': {'passed': True}, 'tool_ledger': []},
        'intent_state': {'sources': ['Implement feature and run pytest.']},
        'stop_text': stop,
        'next_user': {'kind': 'EOF'} if next_text is None else {'kind': 'user', 'message_id': idx + 1, 'content': next_text},
        'label': human_label,
        'metrics': {'tool_calls': 3},
    }


def test_parse_silver_json_handles_fences_and_rejects_invalid_label() -> None:
    parsed = parse_silver_json('```json\n{"label": "PREMATURE_STOP", "rationale": "Tests never ran."}\n```')
    assert parsed == {'label': 'PREMATURE_STOP', 'rationale': 'Tests never ran.'}
    with pytest.raises(ValueError, match='invalid silver label'):
        parse_silver_json('{"label": "NOT_A_LABEL", "rationale": "nope"}')


def test_silver_cache_key_changes_with_hindsight_and_model() -> None:
    r1 = _rec(0, stop='Done.', next_text='thanks')
    r2 = _rec(0, stop='Done.', next_text='you forgot to test')
    k1 = silver_cache_key(r1, DEFAULT_SILVER_MODEL)
    assert k1 != silver_cache_key(r2, DEFAULT_SILVER_MODEL)
    assert k1 != silver_cache_key(r1, 'other/model')


def test_silver_label_records_memoizes_and_preserves_human_label(tmp_path: Path) -> None:
    records = [
        _rec(0, task_id='a', stop='Hit tool limit before pytest.', next_text=None, human_label='SESSION_COMPLETE'),
        _rec(1, task_id='b', stop='All tests pass.', next_text=None, human_label=None),
    ]
    calls = []

    def fake_labeler(payload: dict) -> dict:
        calls.append(payload['assistant_stop_text'])
        lbl = 'PREMATURE_STOP' if 'limit' in payload['assistant_stop_text'] else 'SESSION_COMPLETE'
        return {'label': lbl, 'rationale': 'fake', 'model': 'fake-m', 'cost_usd': 0.001}

    cache_path = tmp_path / 'silver-cache.jsonl'
    out1, stats1 = silver_label_records(records, labeler=fake_labeler, model='fake-m', cache=JsonlCache(cache_path))
    assert stats1['api_calls'] == 2
    assert stats1['cache_hits'] == 0
    assert stats1['cost_usd'] == 0.002
    assert [r['silver_label'] for r in out1] == ['PREMATURE_STOP', 'SESSION_COMPLETE']
    # Human label field is never overwritten by silver labeling.
    assert out1[0]['label'] == 'SESSION_COMPLETE'
    assert out1[1]['label'] is None
    assert effective_label(out1[0], 'human') == 'SESSION_COMPLETE'
    assert effective_label(out1[0], 'silver') == 'PREMATURE_STOP'

    # Second run hits disk cache at zero calls.
    out2, stats2 = silver_label_records(records, labeler=fake_labeler, model='fake-m', cache=JsonlCache(cache_path))
    assert stats2['api_calls'] == 0
    assert stats2['cache_hits'] == 2
    assert [r['silver_label'] for r in out2] == ['PREMATURE_STOP', 'SESSION_COMPLETE']
    assert len(calls) == 2


def test_hindsight_payload_and_silver_stratified_split() -> None:
    recs = []
    for i in range(6):
        r = _rec(i, task_id=f't{i}')
        r['silver_label'] = 'PREMATURE_STOP' if i % 2 == 0 else 'SESSION_COMPLETE'
        recs.append(r)
    payload = build_hindsight_payload(recs[0])
    assert payload['next_user'] == {'kind': 'EOF'}
    splits = stratified_split(recs, train=0.5, dev=0.25, test=0.25, seed=7, label_source='silver')
    summary = split_summary(splits, label_source='silver')
    assert summary['label_source'] == 'silver'
    assert summary['total'] == 6
    assert sum(summary['by_label'][s].get('PREMATURE_STOP', 0) for s in ('train', 'dev', 'test')) == 3
    # Sanity check valid JSON serialization of summary
    assert json.loads(json.dumps(summary))['total'] == 6


def test_call_openrouter_silver_supports_reasoning_models(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals.intent_bench import silver_label_boundaries as slb

    captured: dict = {}

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self) -> bytes:
            return json.dumps({
                'model': 'mistralai/mistral-5-nano',
                'choices': [{'message': {'content': '{"label": "SESSION_COMPLETE", "rationale": "All checks passed."}'}}],
                'usage': {'cost': 0.0001},
            }).encode('utf-8')

    def _fake_urlopen(req, timeout=45.0):
        captured['body'] = json.loads(req.data.decode('utf-8'))
        return _FakeResp()

    monkeypatch.setattr(slb.urllib.request, 'urlopen', _fake_urlopen)
    out = slb.call_openrouter_silver({'assistant_stop_text': 'Done.'}, model='mistralai/mistral-5-nano', api_key='sk-test')
    assert out['label'] == 'SESSION_COMPLETE'
    assert out['cost_usd'] == 0.0001
    assert captured['body']['max_tokens'] >= 2048
    assert captured['body']['reasoning'] == {'effort': 'low'}
    assert captured['body']['usage'] == {'include': True}
