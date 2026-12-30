# Full Benchmark Results: Mistral 5 Nano (`mistral/zdr`) + TypeSafe Jev (`jev-1.16.0`)

**Date:** December 30, 2026 (CET)  
**Actor / Auditor Model:** `mistralai/mistral-5-nano` (`mistralai/mistral-5-nano-20261217`, endpoint `mistral/zdr`)  
**System-One Judge:** TypeSafe `jev-1.16.0` via `$TYPESAFE_API_KEY` (no Anthropic models used)  
**Code Under Test:** `main` (`6b402498175`) + PRs #23, #25, #30, #31, #32 (`c465da149ed`)

---

## 1. Cost & Token Audit (Pre-Run Reconciliation)

- **OpenRouter per-endpoint pricing (`/api/v1/models/mistralai/mistral-5-nano/endpoints`):**
  - Endpoint serving all requests: `mistral/zdr` (`discount: 0.5`, 50% promotional discount).
  - **Regular list price:** **$0.105 / 1M prompt**, **$0.30 / 1M completion**, **$0.0125 / 1M cached input**.
  - **Billed (50% promo) price:** **$0.0525 / 1M prompt**, **$0.15 / 1M completion**, **$0.00625 / 1M cached input**.
  - (`/api/v1/models` surfaces `mistral/contributor`'s discounted rate `$0.042 / $0.12 / $0.005`, which does not support `parallel_tool_calls`.)
- **25-generation receipt audit (`GET /api/v1/generation?id=...`, 17 with cached tokens, 25 with reasoning tokens):**
  - **0/25 mismatches**; `max_abs_diff_usd = $0.0000000000`, `max_rel_diff = 0.0`.
  - Confirmed: `reasoning_tokens` are already counted inside `completion_tokens` and billed at the completion rate; cache discount applies strictly to `cached_tokens`.
- **25-call TypeSafe Jev audit:** all 25 calls resolved to `jev-1.16.0` with `usage = {input_tokens, output_tokens}` (input billed at **$0.042 / 1M tokens**, output free).

---

## 2. Validity Audit & Root Cause Fix (PR #32, commit `c465da149ed`)

In the initial 132-cell `evals/intent_bench` run, invalid-run rates exceeded 10% in Arms A and B:

| Arm | Pre-Fix Invalid | Pre-Fix Truncated | Pre-Fix Valid-Only Pass | Pre-Fix ITT Pass | Post-Fix Invalid | Post-Fix Pass (Valid = ITT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 5/33 (15.2%) | 4 | 28/28 (100.0%) | 28/33 (84.8%) | **0/33 (0.0%)** | **33/33 (100.0%)** |
| B | 6/33 (18.2%) | 4 | 27/27 (100.0%) | 27/33 (81.8%) | **0/33 (0.0%)** | **33/33 (100.0%)** |
| D | 0/33 (0.0%) | 0 | 33/33 (100.0%) | 33/33 (100.0%) | **0/33 (0.0%)** | **33/33 (100.0%)** |
| D-cascade | 3/33 (9.1%) | 0 | 30/30 (100.0%) | 30/33 (90.9%) | **0/33 (0.0%)** | **33/33 (100.0%)** |

**Root cause:** Isolated benchmark workers start with a fresh `HERMES_HOME`. In `agent/reasoning_params.py`, `_supports_reasoning_extra_body()` found the OpenRouter disk capability cache cold (`caps is None`) and fell back to `_OPENROUTER_REASONING_PREFIXES`, which omitted `"mistralai/"`. As a result, `AIAgent` silently dropped `reasoning_config={"effort": "low"}` from `extra_body`, leaving Mistral 5 Nano on default `high` reasoning until single-turn outputs hit the 16,384-token cap.

**Fix:** Updated `agent/reasoning_params.py` (PR #32, commit `c465da149ed`) to honor explicit `reasoning_config` when the OpenRouter capability cache is cold (and added `"mistralai/"` to fallback prefixes). Rerunning only the 14 previously invalid cells yielded **14/14 valid passes (0.0% invalid across all 132 cells)**.

---

## 3. Full `evals/intent_v1` Results (7 Live Cases × 4 Arms = 28 Cells)

Zero infrastructure-invalid cells (0/28). Regular list prices shown alongside billed promo and cold-start uncached totals.

| Arm | Pass | Wilson 95% CI | Regular Cached (USD) | Regular Cold-Start (USD) | Billed Cached (USD) | Jev (USD) | Mean Actor Wall (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| A | 4/7 (57.1%) | [25.1%, 84.2%] | $0.0123 | $0.0154 | $0.0061 | $0.0009 | 9.86 |
| B | 6/7 (85.7%) | [48.7%, 97.4%] | $0.0163 | $0.0304 | $0.0082 | $0.0009 | 12.73 |
| C | 5/7 (71.4%) | [35.9%, 91.8%] | $0.0162 | $0.0291 | $0.0081 | $0.0060 | 12.77 |
| D | 6/7 (85.7%) | [48.7%, 97.4%] | $0.0148 | $0.0272 | $0.0074 | $0.0062 | 10.39 |

- **Paired exact McNemar:** A vs D (`0 vs 2`, **p = 0.50**), A vs B (**p = 0.50**), C vs D (**p = 1.00**). Directional +28.6 pp lift for Arms B and D over A, **not statistically significant at n = 7**.

---

## 4. Full `evals/intent_bench` Results (11 Tasks × 3 Trials × 4 Arms = 132 Cells, Post-Fix)

| Arm | Valid Pass | Wilson 95% CI | Regular Cached Total | Regular Cold-Start Total | Billed Cached Total | Mean Wall (s) | Median Wall (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| A | 33/33 (100.0%) | [89.6%, 100.0%] | $0.3274 | $0.9140 | $0.1637 | 61.78 | 43.62 |
| B | 33/33 (100.0%) | [89.6%, 100.0%] | $0.4184 | $1.4671 | $0.2092 | 78.95 | 44.87 |
| D | 33/33 (100.0%) | [89.6%, 100.0%] | $0.4053 | $1.4745 | $0.2027 | 74.72 | 42.06 |
| D-cascade | 33/33 (100.0%) | [89.6%, 100.0%] | $0.3738 | $1.2955 | $0.1869 | 71.72 | 45.96 |

- **Pass-rate significance:** All four arms are **at ceiling (33/33 = 100.0%)** post-fix (all paired exact McNemar **p = 1.00**, not significant). Pre-fix valid-only matched pairs were likewise 100.0% across all arms (all **p = 1.00**); the apparent pre-fix ITT advantage of D over B (`p = 0.0312`) and A (`p = 0.0625`) was entirely an artifact of the cold-cache reasoning bug.
- **Paired bootstrap cost & latency (n = 33 matched `(task, trial)` pairs, 5,000 resamples):**
  - **D minus A:** Regular cached **+$0.00236/cell** (95% CI `[+$0.00059, +$0.00464]`, **significant**); regular cold-start **+$0.01698/cell** (`[+$0.00691, +$0.03101]`, **significant**); wall latency **+12.94s/cell** (`[+3.61s, +24.42s]`, **significant**).
  - **D minus B:** Regular cached `-$0.00040` (`[-$0.00233, +$0.00120]`, **not significant**); wall `-4.24s` (`[-18.84s, +8.12s]`, **not significant**).
  - **D-cascade minus D:** Regular cached `-$0.00096` (`[-$0.00275, +$0.00057]`, **not significant**); regular cold-start `-$0.00542` (`[-$0.01493, +$0.00218]`, **not significant**); wall `-2.99s` (`[-11.71s, +5.12s]`, **not significant**).

---

## 5. Expanded PR #23 Replay Evaluation (223 Real Session Boundaries)

Extracted 223 stop boundaries from all 132 `intent_bench` sessions and silver-labeled them with `mistralai/mistral-5-nano` ($0.0238 billed / $0.0475 regular list): **13 `PREMATURE_STOP`**, **61 `LEGIT_PHASE_BOUNDARY`**, **117 `SESSION_COMPLETE`**, **32 `USER_STEER_OR_SCOPE_CHANGE`**.

| Provider | Precision (95% CI) | Recall (95% CI) | F1 | False-Nag | False-DONE | Abstention | Brier `p_inc` | Mean Latency | Mean Tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `typesafe` (`jev-1.16.0`) | **1.000** [1.00, 1.00] | 0.462 [0.23, 0.69] | **0.6315** | **0.00%** | **7.69%** | 74.4% | **0.1016** | **122.3 ms** | 5,692 |
| `cascade` (`jev-1.16.0` → `mistral-5-nano`) | 0.546 [0.27, 0.82] | 0.462 [0.23, 0.69] | 0.5000 | 2.81% | 15.38% | 72.2% | 0.1053 | **466.8 ms** | 6,104 |
| `auxiliary` (`mistral-5-nano` direct) | 0.438 [0.19, 0.69] | 0.539 [0.31, 0.85] | 0.4828 | 5.06% | 30.77% | 17.5% | 0.1092 | 5,811.1 ms | 6,065 |

### Stage-1 Jev Pareto Routing Curve (Observed Stage-1 Posteriors, n = 219)
| `p(incomplete)` Threshold | `PREMATURE_STOP` Route Recall | Stage-2 Escalation Rate | TP / FP / TN / FN |
| ---: | ---: | ---: | --- |
| 0.30 | 84.6% (11/13) | 36.1% | 11 / 68 / 138 / 2 |
| 0.50 | 76.9% (10/13) | 12.8% | 10 / 18 / 188 / 3 |
| 0.60 | 69.2% (9/13) | 7.3% | 9 / 7 / 199 / 4 |
| 0.65 | 69.2% (9/13) | 6.9% | 9 / 6 / 200 / 4 |
| 0.70 | 69.2% (9/13) | 6.4% | 9 / 5 / 201 / 4 |

**Key replay insight:** `jev-1.16.0` alone beat `mistralai/mistral-5-nano` direct on F1 (0.632 vs 0.483), false-nag rate (0.0% vs 5.1%), false-DONE rate (7.7% vs 30.8%), Brier score (0.1016 vs 0.1092), and latency (122 ms vs 5,811 ms, **47.5× faster**). Escalating Stage-1 Jev to a *weaker* Stage-2 model (`mistral-5-nano`) degraded precision (1.00 → 0.55) and doubled false-DONE (7.7% → 15.4%). The Pareto routing curve shows Stage-1 Jev can escalate 69–77% of premature stops at only 6–13% Stage-2 load — making it an ideal front gate for a *stronger* Stage-2 auditor when budget permits.
