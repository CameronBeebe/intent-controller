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

export function intentLine(intent: IntentSnapshot | null): IntentLine | null {
  if (!intent) {
    return null
  }

  const score = intent.visual_confidence
  const known = typeof score === 'number' && Number.isFinite(score)
  const glyph = !known ? '?' : score >= 0.8 ? '●' : score >= 0.5 ? '•' : '·'
  const tone: IntentLine['tone'] = !known ? 'muted' : score >= 0.8 ? 'ok' : score >= 0.5 ? 'warn' : 'error'

  const labelParts = [`intent r${intent.revision}`]

  if (intent.user_edited) {
    labelParts.push('user-edited')
  }

  const details: string[] = []

  if (intent.paused || intent.decision === 'PAUSED') {
    details.push('paused')
  } else if (intent.decision === 'WAIT' || intent.decision === 'WAIT_FOR_EVENT') {
    details.push('waiting')
  } else if (intent.decision === 'BLOCKED') {
    details.push('blocked')
  } else if (intent.decision === 'DONE' || intent.decision === 'COMPLETE') {
    details.push('done')
  } else if ((intent.stagnation_integral ?? 0) >= 3 || (intent.oscillation_count ?? 0) >= 2) {
    details.push(`stalled I=${intent.stagnation_integral ?? 0}`)
  }

  if (known) {
    details.push(`F=${score.toFixed(2)}`)
  }

  return {
    aim: intent.outcome || 'Ready for a task',
    detail: details.join(' · '),
    glyph,
    label: labelParts.join(' '),
    tone
  }
}

export function useIntentLine(): IntentLine | null {
  const snapshot = useStore($intentSnapshot)
  const { sid } = useStore($uiState)

  return snapshot.sid === sid ? intentLine(snapshot.intent) : null
}
