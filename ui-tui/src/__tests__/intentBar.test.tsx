import type { IntentSnapshot } from '@hermes/shared/gateway-events'
import { describe, expect, it } from 'vitest'

import { intentLine } from '../app/intentStatus.js'

const sampleIntent = (overrides: Partial<IntentSnapshot> = {}): IntentSnapshot => ({
  coherence_status: 'coherent',
  current_request: 'Verify TUI bar',
  decision: 'CONTINUE_NOW',
  error_signals: [],
  extraction_status: 'extracted',
  fidelity_phase: 'reconciliation',
  fidelity_probabilities: { consistent: 0.95, coverage: 0.95, unsupported: 0.05 },
  fidelity_revision: 2,
  fidelity_target: 'working',
  fields: { outcome: 'Maintain coherent intent' },
  frechet_lower: 0.85,
  frechet_upper: 0.95,
  origins: { outcome: 'inferred' },
  oscillation_count: 0,
  outcome: 'Maintain coherent intent',
  paused: false,
  pending_decision: '',
  pending_outcome: '',
  pins: [],
  progress_derivative: 1,
  revision: 2,
  stagnation_integral: 0,
  subgoals: [],
  trajectory: [],
  user_edited: false,
  validation: 'ACCEPTED',
  visual_confidence: 0.857375,
  working_status: 'validated',
  ...overrides
})

describe('intentLine', () => {
  it('returns null when intent is disabled', () => {
    expect(intentLine(null)).toBeNull()
  })

  it('formats high-confidence working aim and stalled indicator', () => {
    const high = intentLine(sampleIntent())
    expect(high).toMatchObject({
      aim: 'Maintain coherent intent',
      glyph: '●',
      label: 'intent r2',
      tone: 'ok'
    })
    expect(high?.detail).toContain('F=0.86')

    const stalled = intentLine(sampleIntent({ stagnation_integral: 3, visual_confidence: 0.42 }))
    expect(stalled?.glyph).toBe('·')
    expect(stalled?.tone).toBe('error')
    expect(stalled?.detail).toContain('stalled I=3')

    const unknown = intentLine(sampleIntent({ outcome: '', visual_confidence: null }))
    expect(unknown?.glyph).toBe('?')
    expect(unknown?.aim).toBe('Ready for a task')
  })
})
