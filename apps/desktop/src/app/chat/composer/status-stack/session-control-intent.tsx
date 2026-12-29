import { memo, useCallback, useState } from 'react'

import { StatusControlRow } from '@/components/chat/status-control-row'
import { StatusRow } from '@/components/chat/status-row'
import { StatusSection } from '@/components/chat/status-section'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import {
  runSessionControlAction,
  type SessionControlAction,
  type SessionControlActionArgs,
  type SessionControlIntent
} from '@/store/session-control'

const INTENT_FIELDS = ['outcome', 'verification', 'constraints', 'boundaries', 'questions'] as const
type IntentField = (typeof INTENT_FIELDS)[number]

interface IntentSectionProps {
  intent: SessionControlIntent
  onFeedback: (error: string | null, success: string | null) => void
  pendingAction: SessionControlAction | null
  sessionId: string | null
}

function signalTone(score: number | null): { glyph: string; toneClass: string; title: string } {
  if (score === null || !Number.isFinite(score)) {
    return { glyph: '?', toneClass: 'text-muted-foreground', title: 'Fidelity unknown' }
  }

  if (score >= 0.8) {
    return { glyph: '●', toneClass: 'text-emerald-500', title: `High fidelity (${score.toFixed(2)})` }
  }

  if (score >= 0.5) {
    return { glyph: '•', toneClass: 'text-amber-500', title: `Working fidelity (${score.toFixed(2)})` }
  }

  return { glyph: '·', toneClass: 'text-destructive', title: `Low fidelity (${score.toFixed(2)})` }
}

function executionTag(intent: SessionControlIntent): string | null {
  if (intent.paused || intent.decision === 'PAUSED') {
    return 'paused'
  }

  if (intent.decision === 'WAIT' || intent.decision === 'WAIT_FOR_EVENT') {
    return 'waiting'
  }

  if (intent.decision === 'BLOCKED') {
    return 'blocked'
  }

  if (intent.decision === 'DONE' || intent.decision === 'COMPLETE') {
    return 'done'
  }

  if (intent.stagnation_integral >= 3 || intent.oscillation_count >= 2) {
    return `stalled (I=${intent.stagnation_integral})`
  }

  return null
}

function trendLabel(derivative: number): string | null {
  if (derivative > 0) {
    return 'converging'
  }

  if (derivative < 0) {
    return 'diverging'
  }

  return null
}

function formatIntentHeader(intent: SessionControlIntent): string {
  const execTag = executionTag(intent)
  const trend = trendLabel(intent.progress_derivative)
  const parts = [`Intent r${intent.revision}`, intent.user_edited ? 'user-edited' : null, execTag ?? trend]

  return parts.filter(Boolean).join(' · ')
}

function IntentDetailsDialog({
  intent,
  isBusy,
  onAction,
  onEditField,
  onOpenChange,
  open
}: {
  intent: SessionControlIntent
  isBusy: boolean
  onAction: (action: SessionControlAction, args?: SessionControlActionArgs) => Promise<boolean>
  onEditField: (field: IntentField) => void
  onOpenChange: (open: boolean) => void
  open: boolean
}) {
  const hasBounds =
    intent.visual_confidence !== null && intent.frechet_lower !== null && intent.frechet_upper !== null

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{`Intent workspace · r${intent.revision}`}</DialogTitle>
          <DialogDescription>
            {`Decision: ${intent.decision} · Coherence: ${intent.coherence_status} · Stagnation I=${intent.stagnation_integral} · Trend Δ=${intent.progress_derivative}`}
          </DialogDescription>
        </DialogHeader>
        <div className="max-h-[60vh] space-y-3 overflow-y-auto py-2 text-xs">
          <div className="space-y-1.5">
            <div className="font-medium text-muted-foreground">Authoritative & inferred fields</div>
            {INTENT_FIELDS.map(field => {
              const value = intent.fields[field] ?? (field === 'outcome' ? intent.outcome : '')
              const isPinned = intent.pins.includes(field)
              const origin = intent.origins[field] ?? 'inferred'

              return (
                <div
                  className="flex items-start justify-between gap-2 rounded border border-(--ui-stroke-tertiary)/60 p-2"
                  key={field}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5 font-medium">
                      <span className="capitalize">{field}</span>
                      <span className="text-[0.65rem] text-muted-foreground">
                        {origin === 'user' ? 'user-edited' : 'inferred'}
                        {isPinned ? ' · pinned' : ''}
                      </span>
                    </div>
                    <div className="mt-0.5 break-words text-foreground/90">{value || '—'}</div>
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    <Button disabled={isBusy} onClick={() => onEditField(field)} size="micro" type="button" variant="ghost">
                      Edit
                    </Button>
                    <Button
                      disabled={isBusy}
                      onClick={() => void onAction(isPinned ? 'intent.unpin' : 'intent.pin', { field })}
                      size="micro"
                      type="button"
                      variant="ghost"
                    >
                      {isPinned ? 'Unpin' : 'Pin'}
                    </Button>
                  </div>
                </div>
              )
            })}
          </div>

          {intent.current_request && (
            <div>
              <div className="font-medium text-muted-foreground">Immediate request</div>
              <div className="mt-0.5 break-words text-foreground/90">{intent.current_request}</div>
            </div>
          )}

          <div>
            <div className="font-medium text-muted-foreground">Fidelity bounds (Fréchet–Hoeffding)</div>
            <div className="mt-0.5 font-mono text-[0.7rem] text-foreground/85">
              {hasBounds
                ? `[${(intent.frechet_lower as number).toFixed(2)}, joint=${(intent.visual_confidence as number).toFixed(2)}, ${(intent.frechet_upper as number).toFixed(2)}]`
                : 'Unassessed / stale for current revision'}
            </div>
            {Object.keys(intent.fidelity_probabilities).length > 0 && (
              <div className="mt-0.5 font-mono text-[0.68rem] text-muted-foreground">
                {Object.entries(intent.fidelity_probabilities)
                  .map(([k, v]) => `p(${k})=${v.toFixed(2)}`)
                  .join(' · ')}
              </div>
            )}
          </div>

          {intent.trajectory.length > 0 && (
            <div>
              <div className="font-medium text-muted-foreground">Recent trajectory</div>
              <ul className="mt-1 space-y-0.5 font-mono text-[0.68rem] text-muted-foreground">
                {intent.trajectory.slice(-6).map((ev, idx) => (
                  <li key={`${ev.revision}-${ev.kind}-${idx}`}>{`r${ev.revision} [${ev.kind}] ${ev.label}`}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
        <DialogFooter>
          <Button onClick={() => onOpenChange(false)} size="sm" type="button">
            Close
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

export const SessionControlIntentSection = memo(function SessionControlIntentSection({
  intent,
  onFeedback,
  pendingAction,
  sessionId
}: IntentSectionProps) {
  const { t } = useI18n()
  const ctrl = t.statusStack.control

  const [detailsOpen, setDetailsOpen] = useState(false)
  const [editField, setEditField] = useState<IntentField | null>(null)
  const [editText, setEditText] = useState('')
  const [editError, setEditError] = useState<string | null>(null)

  const isBusy = !sessionId || Boolean(pendingAction)
  const signal = signalTone(intent.visual_confidence)
  const activeSubgoals = intent.subgoals.filter(g => g.status === 'active')
  const pausePending = pendingAction === 'intent.pause' || pendingAction === 'intent.resume'
  const pauseIcon = pausePending ? 'loading' : intent.paused ? 'debug-continue' : 'debug-pause'
  const pauseLabel = intent.paused ? 'Resume intent control' : 'Pause intent control'

  const handleAction = useCallback(
    async (action: SessionControlAction, args?: SessionControlActionArgs): Promise<boolean> => {
      if (!sessionId) {
        return false
      }

      onFeedback(null, null)

      try {
        await runSessionControlAction(sessionId, action, args)
        onFeedback(null, ctrl.actionSucceeded)

        return true
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        onFeedback(ctrl.actionFailed(msg), null)

        return false
      }
    },
    [ctrl, onFeedback, sessionId]
  )

  const openEditor = useCallback(
    (field: IntentField) => {
      if (!sessionId) {
        return
      }

      setEditField(field)
      setEditText(intent.fields[field] ?? (field === 'outcome' ? intent.outcome : ''))
      setEditError(null)
    },
    [intent.fields, intent.outcome, sessionId]
  )

  const submitEdit = useCallback(async () => {
    if (!editField) {
      return
    }

    const trimmed = editText.trim()

    if (!trimmed) {
      setEditError('Value cannot be empty.')

      return
    }

    const ok = await handleAction('intent.edit', { field: editField, text: trimmed })

    if (ok) {
      setEditField(null)
      setEditError(null)
    }
  }, [editField, editText, handleAction])

  return (
    <>
      <StatusSection
        accessory={
          <div className="flex items-center gap-0.5">
            <Tip label={pauseLabel}>
              <Button
                aria-label={pauseLabel}
                className="size-6 p-0 text-muted-foreground hover:text-foreground"
                disabled={isBusy}
                onClick={() => void handleAction(intent.paused ? 'intent.resume' : 'intent.pause')}
                size="icon-xs"
                type="button"
                variant="ghost"
              >
                <Codicon name={pauseIcon} size="0.8rem" />
              </Button>
            </Tip>
            <Tip label="Edit overarching aim">
              <Button
                aria-label="Edit overarching aim"
                className="size-6 p-0 text-muted-foreground hover:text-foreground"
                disabled={isBusy}
                onClick={() => openEditor('outcome')}
                size="icon-xs"
                type="button"
                variant="ghost"
              >
                <Codicon name="edit" size="0.8rem" />
              </Button>
            </Tip>
            <Tip label={ctrl.viewDetails}>
              <Button
                aria-label={ctrl.viewDetails}
                className="size-6 p-0 text-muted-foreground hover:text-foreground"
                onClick={() => setDetailsOpen(true)}
                size="icon-xs"
                type="button"
                variant="ghost"
              >
                <Codicon name="eye" size="0.8rem" />
              </Button>
            </Tip>
          </div>
        }
        defaultCollapsed={false}
        icon={
          <span aria-label={signal.title} className={`inline-flex items-center font-mono text-xs ${signal.toneClass}`} title={signal.title}>
            {signal.glyph}
          </span>
        }
        label={formatIntentHeader(intent)}
      >
        <div>
          <StatusControlRow className="text-[0.73rem] leading-4 text-foreground/92 break-words" icon="compass">
            {intent.outcome || 'Ready for a task'}
          </StatusControlRow>
          {intent.error_signals.length > 0 && (
            <StatusControlRow className="text-[0.68rem] text-amber-500/90" icon="warning">
              {`Discrepancies: ${intent.error_signals.join(', ')}`}
              {intent.stagnation_integral > 0 ? ` · I=${intent.stagnation_integral}` : ''}
            </StatusControlRow>
          )}
          {activeSubgoals.slice(0, 3).map(sg => (
            <StatusRow
              className="text-[0.68rem] text-muted-foreground/85"
              key={sg.id}
              leading={<Codicon className="text-muted-foreground/65" name="circle-outline" size="0.72rem" />}
            >
              {sg.text}
            </StatusRow>
          ))}
        </div>
      </StatusSection>

      {/* Edit field dialog */}
      <Dialog onOpenChange={open => !open && setEditField(null)} open={editField !== null}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>{editField ? `Edit intent ${editField}` : 'Edit intent'}</DialogTitle>
            <DialogDescription>
              Authoritative user edits increment the intent revision and fence stale tool plans.
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-2 py-2">
            <textarea
              aria-label={editField ? `Intent ${editField}` : 'Intent value'}
              className="w-full rounded-md border border-(--ui-stroke-secondary) bg-transparent px-2.5 py-2 text-xs text-foreground focus:outline-none focus:ring-1 focus:ring-(--ui-accent)"
              maxLength={1000}
              onChange={e => setEditText(e.target.value)}
              rows={3}
              value={editText}
            />
            {editError && <p className="text-xs text-destructive">{editError}</p>}
          </div>
          <DialogFooter>
            <Button onClick={() => setEditField(null)} size="sm" type="button" variant="ghost">
              Cancel
            </Button>
            <Button disabled={isBusy} onClick={() => void submitEdit()} size="sm" type="button">
              Save revision
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <IntentDetailsDialog
        intent={intent}
        isBusy={isBusy}
        onAction={handleAction}
        onEditField={openEditor}
        onOpenChange={setDetailsOpen}
        open={detailsOpen}
      />
    </>
  )
})
