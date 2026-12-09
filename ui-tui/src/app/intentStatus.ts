import type { IntentSnapshot } from '@hermes/shared/gateway-events'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

import { $uiState } from './uiStore.js'

export const $intentSnapshot = atom<{ intent: IntentSnapshot | null; sid: string | null }>({
  intent: null,
  sid: null
})

export function applyIntentSnapshot(sid: string | null, intent: IntentSnapshot | null = null) {
  const previous = $intentSnapshot.get()

  if (previous.sid !== sid || JSON.stringify(previous.intent) !== JSON.stringify(intent)) {
    $intentSnapshot.set({ intent, sid })
  }
}

export interface IntentLine {
  aim: string
  detail: string
  glyph: string
  label: string
  tone: 'accent' | 'error' | 'muted' | 'ok' | 'warn'
}

function intentSignal(score: number | null | undefined): { glyph: string; known: boolean; tone: IntentLine['tone'] } {
  if (typeof score !== 'number' || !Number.isFinite(score)) {
    return { glyph: '?', known: false, tone: 'muted' }
  }

  if (score >= 0.8) {
    return { glyph: '●', known: true, tone: 'ok' }
  }

  if (score >= 0.5) {
    return { glyph: '•', known: true, tone: 'warn' }
  }

  return { glyph: '·', known: true, tone: 'error' }
}

const DECISION_LABELS: Record<string, string> = {
  BLOCKED: 'blocked',
  COMPLETE: 'done',
  DONE: 'done',
  PAUSED: 'paused',
  WAIT: 'waiting',
  WAIT_FOR_EVENT: 'waiting'
}

function intentStatusDetail(intent: IntentSnapshot): string | null {
  if (intent.paused) {
    return 'paused'
  }

  const mapped = DECISION_LABELS[intent.decision]

  if (mapped) {
    return mapped
  }

  const stagnation = intent.stagnation_integral ?? 0

  if (stagnation >= 3 || (intent.oscillation_count ?? 0) >= 2) {
    return `stalled I=${stagnation}`
  }

  return null
}

export function intentLine(intent: IntentSnapshot | null): IntentLine | null {
  if (!intent) {
    return null
  }

  const { glyph, known, tone } = intentSignal(intent.visual_confidence)
  const label = intent.user_edited ? `intent r${intent.revision} user-edited` : `intent r${intent.revision}`
  const status = intentStatusDetail(intent)
  const details = [status, known ? `F=${(intent.visual_confidence as number).toFixed(2)}` : null].filter(Boolean)

  return {
    aim: intent.outcome || 'Ready for a task',
    detail: details.join(' · '),
    glyph,
    label,
    tone
  }
}

export function useIntentLine(): IntentLine | null {
  const snapshot = useStore($intentSnapshot)
  const { sid } = useStore($uiState)

  return snapshot.sid === sid ? intentLine(snapshot.intent) : null
}
