import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import * as sessionControlStore from '@/store/session-control'

import { SessionControlIntentSection } from './session-control-intent'

const SAMPLE_INTENT: sessionControlStore.SessionControlIntent = {
  coherence_status: 'coherent',
  current_request: 'Verify CLI and Desktop',
  decision: 'CONTINUE_NOW',
  error_signals: ['incomplete'],
  extraction_status: 'extracted',
  fidelity_phase: 'reconciliation',
  fidelity_probabilities: { consistent: 0.94, coverage: 0.93, unsupported: 0.1 },
  fidelity_revision: 2,
  fidelity_target: 'working',
  fields: {
    boundaries: 'No production changes',
    constraints: '',
    outcome: 'Ship intent controller on CLI and Desktop',
    questions: '',
    verification: 'Run unit tests'
  },
  frechet_lower: 0.77,
  frechet_upper: 0.9,
  origins: {
    boundaries: 'user',
    constraints: 'inferred',
    outcome: 'inferred',
    questions: 'inferred',
    verification: 'inferred'
  },
  oscillation_count: 0,
  outcome: 'Ship intent controller on CLI and Desktop',
  paused: false,
  pending_decision: '',
  pending_outcome: '',
  pins: ['boundaries'],
  progress_derivative: 0,
  revision: 2,
  stagnation_integral: 3,
  subgoals: [
    {
      id: 'sg-1',
      origin: 'inferred',
      revision: 2,
      sources: [],
      status: 'active',
      text: 'Render intent card in Desktop status stack'
    }
  ],
  trajectory: [{ kind: 'revise', label: 'Actor working interpretation applied', revision: 2 }],
  user_edited: false,
  validation: 'ACCEPTED',
  visual_confidence: 0.78678,
  working_status: 'validated'
}

describe('SessionControlIntentSection', () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('renders working aim, active subgoals, stagnation signal, and dispatches pause/edit actions', async () => {
    const runSpy = vi
      .spyOn(sessionControlStore, 'runSessionControlAction')
      .mockResolvedValue({ display: null, message: null, notice: null, output: 'ok', type: 'exec' })
    const onFeedback = vi.fn()

    const view = render(
      <I18nProvider configClient={null} initialLocale="en">
        <SessionControlIntentSection
          intent={SAMPLE_INTENT}
          onFeedback={onFeedback}
          pendingAction={null}
          sessionId="sess-intent"
        />
      </I18nProvider>
    )

    expect(view.container.textContent).toContain('Intent r2')
    expect(view.container.textContent).toContain('stalled (I=3)')
    expect(view.container.textContent).toContain('Ship intent controller on CLI and Desktop')
    expect(view.container.textContent).toContain('Discrepancies: incomplete')
    expect(view.container.textContent).toContain('Render intent card in Desktop status stack')

    fireEvent.click(view.getByLabelText('Pause intent control'))
    await waitFor(() => {
      expect(runSpy).toHaveBeenCalledWith('sess-intent', 'intent.pause', undefined)
    })

    fireEvent.click(view.getByLabelText('Edit overarching aim'))
    const input = view.getByLabelText('Intent outcome') as HTMLTextAreaElement
    fireEvent.change(input, { target: { value: 'Updated authoritative outcome' } })
    fireEvent.click(view.getByText('Save revision'))
    await waitFor(() => {
      expect(runSpy).toHaveBeenCalledWith('sess-intent', 'intent.edit', {
        field: 'outcome',
        text: 'Updated authoritative outcome'
      })
    })
  })

  it('keeps intent details visible but disables changes during a read-only preview', () => {
    const runSpy = vi
      .spyOn(sessionControlStore, 'runSessionControlAction')
      .mockResolvedValue({ display: null, message: null, notice: null, output: 'ok', type: 'exec' })

    const view = render(
      <I18nProvider configClient={null} initialLocale="en">
        <SessionControlIntentSection
          intent={SAMPLE_INTENT}
          onFeedback={vi.fn()}
          pendingAction={null}
          sessionId={null}
        />
      </I18nProvider>
    )

    expect(view.container.textContent).toContain('Ship intent controller on CLI and Desktop')
    const pause = view.getByLabelText('Pause intent control') as HTMLButtonElement
    const edit = view.getByLabelText('Edit overarching aim') as HTMLButtonElement
    expect(pause.disabled).toBe(true)
    expect(edit.disabled).toBe(true)
    fireEvent.click(pause)
    fireEvent.click(edit)
    expect(view.queryByLabelText('Intent outcome')).toBeNull()

    fireEvent.click(view.getByLabelText('View details'))
    expect(view.getAllByText('Pin').length + view.getAllByText('Unpin').length).toBeGreaterThan(0)
    for (const label of ['Edit', 'Pin', 'Unpin']) {
      for (const button of view.queryAllByText(label)) {
        expect((button.closest('button') as HTMLButtonElement).disabled).toBe(true)
        fireEvent.click(button)
      }
    }
    expect(runSpy).not.toHaveBeenCalled()

    view.rerender(
      <I18nProvider configClient={null} initialLocale="en">
        <SessionControlIntentSection
          intent={SAMPLE_INTENT}
          onFeedback={vi.fn()}
          pendingAction={null}
          sessionId="sess-intent"
        />
      </I18nProvider>
    )
    expect((view.getByLabelText('Pause intent control') as HTMLButtonElement).disabled).toBe(false)
  })
})
