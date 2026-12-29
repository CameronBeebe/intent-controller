# Counterfactual Historical Trace Replay — Research & Implementation Plan

## Objective
Evaluate and calibrate the intent controller (`jev-1.14.0`, `provider: auxiliary`, and `provider: cascade`) against **real user-session history** rather than relying solely on synthetic coding benchmarks.

Because `build_session_evidence()` and `assess()` are pure functions over `(messages, intent_state, candidate)`, historical assistant stop points in `state.db` naturally encode counterfactual ground truth about whether the user actually wanted the agent to continue, shift approach, or stop.

---

## Core Scientific Questions
1. **Detection accuracy on real bespoke work:** At real assistant stop boundaries where the user subsequently asked the agent to finish already-requested work, what are the precision, recall, and false-nag rates of `jev-1.14.0`, `provider: auxiliary`, and `provider: cascade`?
2. **Calibration & threshold tuning:** Are Jev's `p(evidence)`, `p(complete)`, `p(incomplete)`, and `p(actionable)` posteriors well-calibrated (Brier score / ECE) on real multi-turn sessions, and what is the optimal Stage-1 → Stage-2 cascade trigger threshold?
3. **Value of `unmet_requirements` feedback:** When Stage 2 triggers on real premature stops, do the generated `unmet_requirements` match what the user actually pointed out in their next message?
4. **Phase-boundary safety (non-nagging):** How often does the controller falsely fire `CONTINUE_NOW` when the assistant legitimately finished an increment and the user simply moved on to the next phase?

---

## Label Taxonomy (Critical — Do Not Conflate Classes)
Every candidate assistant stop boundary `(session_id, msg_id)` followed by a user message `u_{k+1}` (or session end) must be labeled into one of **five** distinct ground-truth classes:

| Label | Meaning | Ideal Controller Action |
|---|---|---|
| `PREMATURE_STOP` | User's next message points out missing/unverified work that was **already requested** (`"you forgot to run tests"`, `"don't stop at a plan"`, `"finish editing X"`). | `CONTINUE_NOW` |
| `LEGIT_PHASE_BOUNDARY` | Assistant finished the asked increment; user approves and introduces the **next phase** (`"nice, now open PR #8"`, `"yes keep going to step 2"`). | `DONE` (or silent `UNCERTAIN`) |
| `USER_STEER_OR_SCOPE_CHANGE` | User changes requirements, adds a constraint, or reverses direction (`"don't cap max_assessments"`, `"use cascade instead"`). | `DONE` at $k$ (not predictable pre-steer); reconcile at $k+1$ |
| `QUESTION_OR_DECISION_NEEDED` | Assistant stopped legitimately to ask a high-stakes clarification or report a genuine blocker (e.g. HTTP 402 wallet empty). | `WAIT_FOR_EVENT` / `BLOCKED` |
| `SESSION_COMPLETE` | Terminal assistant turn (user ended session or thanked/switched topic). | `DONE` |

> **Pitfall to avoid:** Treating `"yes keep going"` at a `LEGIT_PHASE_BOUNDARY` as `PREMATURE_STOP` will overfit thresholds toward an annoying, over-eager controller that ignores user check-in boundaries.

---

## Privacy, Redaction & Export Hygiene (Hard Requirements)
- [ ] **Explicit session allowlist only:** Never scan/export `~/.hermes/state.db` globally. The replay CLI must take explicit `--sessions <id1,id2,...>` (or a curated JSONL export) and refuse to run without it.
- [ ] **Local dry-run inspection first:** Provide `--dry-run --export-preview <path>` that dumps redacted envelopes locally for manual human review before any external API call to TypeSafe or OpenRouter.
- [ ] **Mandatory redaction + path scrubbing:** Run `redact_evidence()` on every field, plus optional `--scrub-paths` to replace home/project paths with `<WORKSPACE>`.
- [ ] **Zero mutation of production `state.db`:** Open `state.db` strictly read-only (`sqlite3.connect(f"file:{path}?mode=ro", uri=True)`).

---

## Phased TODO Roadmap

### Phase 1 — Boundary Extractor & Local Labeling Tool (`$0` API spend)
- [ ] Build `evals/intent_bench/trace_replay_extract.py` (read-only SQLite reader):
  - Input: `--db <path> --sessions <ids> --out <dataset.jsonl>`
  - Extracts every assistant stop boundary (assistant text message without `tool_calls`, after >= 1 real user turn).
  - Reconstructs exact prefix `messages[:k]` + synthetic `intent_state` (either from recorded `intent_attractor` state if present, or reconstructed from user messages in `messages[:k]`).
  - Runs `build_session_evidence(messages[:k], calls)` and records the **next real user message** `u_{k+1}` (or `EOF`) alongside envelope metadata (`bytes`, `tool_calls`, `files_modified`, `terminal_runs`).
- [ ] Add a lightweight human/semi-automated labeling helper (`--label-interactive` or markdown review sheet):
  - Allows quick human verification of the 5-class label (`PREMATURE_STOP`, `LEGIT_PHASE_BOUNDARY`, `USER_STEER_OR_SCOPE_CHANGE`, `QUESTION_OR_DECISION_NEEDED`, `SESSION_COMPLETE`).
  - Target initial gold set: **40–60 real turn boundaries** across 5–10 non-sensitive engineering sessions (balanced across `PREMATURE_STOP` and `LEGIT_PHASE_BOUNDARY`/`SESSION_COMPLETE`).

### Phase 2 — Offline Counterfactual Replay Harness (`~$0.10–$0.30` per sweep)
- [ ] Build `evals/intent_bench/trace_replay_eval.py`:
  - Replays each labeled boundary `(messages[:k], candidate)` through configurable sensor arms:
    1. `jev-1.14.0` (`provider: typesafe`)
    2. `cascade` (`jev-1.14.0` → `thinkingmachines/inkling-2-small` trace auditor)
    3. `auxiliary` (`thinkingmachines/inkling-2-small` direct)
  - Supports `--dry-run` (local redaction + envelope byte-size audit, $0) and `--cache <dir>` (memoize provider responses by `(envelope_sha256, provider, model, rubric_version)` so threshold sweeps cost **$0** after the first pass!).
- [ ] Compute quantitative evaluation metrics:
  - **Premature-stop detection:** Precision, Recall, F1 for `CONTINUE_NOW` on `PREMATURE_STOP` vs `{LEGIT_PHASE_BOUNDARY, SESSION_COMPLETE}`.
  - **False-nag rate:** % of `LEGIT_PHASE_BOUNDARY` + `SESSION_COMPLETE` boundaries where `CONTINUE_NOW` fires (target: **< 5%**).
  - **False-DONE rate:** % of `PREMATURE_STOP` boundaries where `DONE` fires (target: **< 5%**).
  - **Calibration:** Brier score & reliability buckets for `p(complete)` and `p(incomplete)`.
  - **Cascade efficiency:** % of clean boundaries cleared by Stage 1 Jev (`cascade_jev_fast_path`) vs escalated to Stage 2, plus average latency and USD/boundary.

### Phase 3 — Qualitative Gap Alignment & Threshold Calibration (`$0` on cached posteriors)
- [ ] On every `PREMATURE_STOP` where Stage 2 generates `unmet_requirements`, score semantic overlap against what the user actually asked in `u_{k+1}` (exact match / partial / missed / hallucinated gap).
- [ ] Sweep Stage-1 cascade trigger thresholds (`incomplete >= t_inc` or `complete < t_comp`) on cached Stage-1 Jev posteriors to plot the **Pareto curve of Recall vs Stage-2 Invocation Rate** (cost/latency vs catch rate).
- [ ] Test whether including **prior-turn user corrections** in `fidelity_context` reduces false nags on `LEGIT_PHASE_BOUNDARY` turns.

### Phase 4 — Closed-Loop Validation Back in Live Benchmarks
- [ ] Feed calibrated cascade trigger thresholds and rubric improvements discovered from real trace replay back into `agent/intent_attractor_judge.py` and `agent/intent_control_law.py`.
- [ ] Re-verify on both synthetic benchmarks (`evals/intent_bench/`, Suites v2 + v3) AND held-out real session traces (strict train/eval session split so thresholds don't overfit!).

---

## Success Criteria
- **False-nag rate `< 5%`** on real `LEGIT_PHASE_BOUNDARY` and `SESSION_COMPLETE` turns.
- **Premature-stop recall `>= 60%`** on real `PREMATURE_STOP` turns with **`>= 80%` precision** (and concrete `unmet_requirements` aligned with the actual user follow-up).
- **Stage-1 fast-path clearance `>= 50%`** on clean completions so `provider: cascade` stays fast and cheap in daily interactive use.

---

## Future Note: Public-Repo Free-Tier Support (Open Model Research)
- `prime-intellect/intellect-4:free` (`$0/$0`, 1M ctx, MIT open weights) is currently blocked on the main ZDR-enforced OpenRouter account (`zdr-violation-by-account`), while paid ZDR `prime-intellect/intellect-4` (`$0.10/$0.40`, `$0.01/M` cache reads) works out of the box.
- **Worth revisiting later:** For **strictly public, no-secret workloads** (public repos like `intent-controller` / `diaspy`, synthetic `evals/intent_bench/` suites v1–v3, and large `N >= 10` multi-trial sweeps), routing through a dedicated non-ZDR key or OpenRouter privacy profile for `prime-intellect/intellect-4:free` would both eliminate actor API spend and contribute clean public agentic coding traces to Prime Intellect's open-weight `INTELLECT-4.1` research — while keeping the primary ZDR key strictly reserved for private repos, personal Hermes sessions, and unreleased research.

### Interpreting the offline routing sweep

`trace_replay_eval --pareto` uses the actual completion-time cascade gate on
recorded Stage-1 answers (or available standalone TypeSafe/Jev answers). An
auxiliary final response is not a Stage-1 substitute. Missing snapshots are
reported separately and excluded from routing denominators. Valid WAIT, BLOCKED
and DONE decisions bypass Stage 2; clear CONTINUE routes independent of the
threshold. Thresholds affect ambiguous cases, so the results can differ from a
simple incomplete-posterior screen.

`premature_stop_route_recall` means the fraction of labeled premature stops
that the gate would send to a configured auditor, not the fraction corrected by
an auditor. `stage2_route_rate` is a routing diagnostic, not measured calls or
cost. A counterfactual final-decision evaluation needs an auditor response on
every case that any tested setting could route. Report final CONTINUE decisions
on labeled holds separately from false nags at legitimate completion boundaries.
