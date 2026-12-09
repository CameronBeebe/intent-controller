import { stringWidth, Text } from '@hermes/ink'
import { useStore } from '@nanostores/react'

import { type IntentLine, useIntentLine } from '../app/intentStatus.js'
import { $uiState } from '../app/uiStore.js'
import { compactPreview } from '../lib/text.js'
import type { Theme } from '../theme.js'

/** One compact intent-attractor convergence row above the live-work dock when enabled. */
export function IntentBarView({ cols, line, t }: { cols: number; line: IntentLine | null; t: Theme }) {
  if (!line) {
    return null
  }

  const glyphColor =
    line.tone === 'ok'
      ? t.color.ok
      : line.tone === 'warn'
        ? t.color.warn
        : line.tone === 'error'
          ? t.color.error
          : t.color.muted

  const detailPart = line.detail ? ` · ${line.detail}` : ''
  const head = `${line.glyph} ${line.label}${detailPart} · `

  return (
    <Text wrap="truncate-end">
      <Text color={glyphColor}>{line.glyph}</Text>
      <Text color={t.color.accent}>{` ${line.label}`}</Text>
      {detailPart ? <Text color={t.color.muted}>{detailPart}</Text> : null}
      <Text color={t.color.muted}>{' · '}</Text>
      <Text color={t.color.text}>{compactPreview(line.aim, Math.max(8, cols - stringWidth(head)))}</Text>
    </Text>
  )
}

export function IntentBar({ cols }: { cols: number }) {
  const { theme } = useStore($uiState)

  return <IntentBarView cols={cols} line={useIntentLine()} t={theme} />
}
