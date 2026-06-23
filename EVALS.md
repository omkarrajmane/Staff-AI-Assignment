# Evaluation & Observability Framework — VoltEdge Warranty Agent

> **Scope of this document.** The brief asks us to *describe* how we move this from
> prototype to production grade — metrics, an automated LLM-as-Judge regression
> pipeline, and image-classifier drift monitoring. This file is the standalone,
> reviewer-facing version of that strategy. The exhaustive treatment (full metric
> table, statistical gates, golden-set design) lives in
> [`ARCHITECTURE.md` §9](ARCHITECTURE.md); this is the focused trim.
>
> **What is built vs. described.** The P0 prototype implements the *decision surface*
> these evals grade (deterministic engine, cite-or-abstain RAG, ordinal vision
> validator) and ships a broad pytest suite that already asserts the
> hardest correctness invariants (see §6). The eval *harness* and *observability
> stack* below are design, not running infrastructure — by intent: per the brief,
> evals/observability are a documentation deliverable, not part of the functional
> prototype.

---

## 1. Why this system cannot ship on accuracy alone

A warranty agent's dangerous failure is **not a crash** — it is the system
*confidently doing the wrong thing on a silent failure mode*: denying a covered
claim, approving an excluded one, citing a policy clause that doesn't exist, or
accusing a legitimate reseller of fraud. None of those throw a 500; they surface
as angry customers, chargebacks, and regulatory exposure.

The framework's job is to make every one of those failure modes **loud,
measurable, and gating** — in CI before deploy, and continuously in production
after. Two principles shape everything below:

- **Asymmetric, per-subsystem error cost.** A false *approval* (pays out money,
  invites fraud) and a false *denial* (harms a customer) are different harms with
  different victims. We never collapse them into one "accuracy" number — they are
  weighted, alerted, and gated **separately**.
- **Calibrated abstention is success.** `ESCALATED` / `NEEDS_MORE_INFO` is the
  *correct* output for an ambiguous claim (degraded registry, blurry photo,
  subjective exclusion). Escalation is a first-class measured outcome, not a miss.

---

## 2. Metrics

Grouped by the pipeline stage that produces them. Targets are the production gate;
⚠ marks an **asymmetric-cost metric that pages on a production breach.**

### 2.1 RAG / policy retrieval

| Metric | Definition | Target | How measured |
|---|---|---|---|
| **Context Precision** | Of clauses retrieved, fraction relevant. | ≥ 0.85 | Ragas vs. golden per-clause labels |
| **Context Recall** | Of clauses *needed to decide*, fraction retrieved (the decisive exclusion reached the model). | ≥ 0.95 | Ragas vs. human-annotated governing clauses |
| **Faithfulness / Groundedness** | Fraction of rationale statements entailed by retrieved clauses (no invented policy). | ≥ 0.97 | Ragas + non-Claude judge entailment, cross-validated |
| **Citation Accuracy** | Of cited clause IDs/spans, fraction that exist and verbatim-match the source. | ≥ 0.99 | **Deterministic, non-LLM**: cited `clause_id` + span vs. versioned store |
| **Abstention Correctness** | On below-threshold retrieval, fraction where the agent abstains instead of inventing a clause. | ≥ 0.99 | Cite-or-abstain assertion — any fabricated clause = hard fail |

### 2.2 Vision / visual validator

| Metric | Definition | Target |
|---|---|---|
| **Per-Category P/R** | Per `damage_categories` key (`structural_crack`, `dead_pixels`, `liquid_indicator`, `corrosion`, …) on `{present}`. | P/R ≥ 0.90/class |
| **OCR Field Accuracy** | Per-field match for `receipt_ocr` + `serial_ocr` (date/serial normalised). | ≥ 0.95/field |
| **Confidence Calibration** | Alignment of reported confidence with empirical correctness. | ECE ≤ 0.05 |
| **Invalid-Image Detection** | Recall on the `needs_reupload`/`rejected` arm (don't emit a report for a cat/blur/screenshot). | ≥ 0.97 |
| **No-Fake-Precision Guard** | No smuggled numeric measurements; `dead_pixel_count` non-null **only** from a guided test-pattern. | 1.00 (assertion) |

### 2.3 Decision engine (the verdict)

| Metric | Definition | Target |
|---|---|---|
| **Decision Accuracy (4-way)** | Agreement of `{APPROVED, DENIED, ESCALATED, NEEDS_MORE_INFO}` with golden label (reported as a 4×4 confusion matrix, never a scalar). | ≥ 0.92 |
| **False-Approval Rate (FAR) ⚠** | Of true Deny/Escalate claims, fraction APPROVED. Most expensive error. | Wilson-UB ≤ 0.02 |
| **False-Denial Rate (FDR)** | Of truly-approvable claims, fraction DENIED. | ≤ 0.05 |
| **Subjective-Auto-Deny Violations ⚠** | Claims auto-DENIED on a *subjective* visual exclusion (corrosion/liquid/cosmetic) with no objective fact. | **0 (hard gate)** |
| **Escalation Precision / Recall** | Did we escalate the claims that needed a human — and only those? | ≥ 0.80 / ≥ 0.95 |

### 2.4 Operational SLOs

| Metric | Target | Note |
|---|---|---|
| **Latency** | adjudication p50 ≈ 12–20 s (async); conversational turn responsive | Correctness is primary in *adjudication*; the claim is "put on hold to verify" like a human agent. Conversation stays low-latency on the stateless edge tier. |
| **Cost** | ≈ $0.10–0.20 / fully-automated claim | Vision dominates; routed Sonnet/Opus tiers keep blended cost near the cheap tier |

> The full table also covers the architecture-only subsystems (entitlement
> resolve-accuracy, fraud precision/recall **and a separately-gated
> false-fraud-flag rate**, diagnostic-capture success, ledger over-block, and
> cold-start operating metrics). See [`ARCHITECTURE.md` §9.3](ARCHITECTURE.md).

---

## 3. Automated LLM-as-Judge pipeline (regression testing)

### 3.1 The independence rule

The single most important design choice: **the judge is a non-Claude model.**
The agent runs on Claude/Gemini; the automated judge runs on a strong model from a
*different family*, so there is **no same-family self-grading** in the loop (a
model grading its own family exhibits self-preference and shares its blind spots).
Goldens are **human-adjudicated and locked** — never machine-trusted — and the
fraud cases are authored by an adversarial red team, not the model under test.

### 3.2 Pipeline mechanics

```
PR / merge  ──▶  build agent  ──▶  run eval suite on frozen golden set
                                         │
                 non-Claude judge + Ragas + deterministic harness
                                         ▼
   GATES (block deploy on ANY breach):
     • FAR Wilson-UB > 0.02 .................. ✗ HARD FAIL
     • escalation-recall < 0.95 ............. ✗ HARD FAIL
     • ANY subjective-auto-deny violation ... ✗ HARD FAIL
     • citation / warranty-clock assertion broken ✗ HARD FAIL
     • ANY edge-case assertion fails ........ ✗ HARD FAIL
     • decision-acc / faithfulness regress >2pp vs last-green ✗ FAIL
     • latency p95 / cost regress > budget .. ⚠ WARN
                                         ▼
                 pass → shadow → canary → capacity-aware ramp
```

- **Pointwise reference-based** scoring (against golden reference rationale +
  governing clauses) for regression gates.
- **Pairwise** (both orderings, agreement required, ties → human) for promotion.
- The judge emits **forced structured output** — `{"score", "violations", "evidence": "<cited span>"}` — and must cite the span it judges.
- **Bias countermeasures:** position bias (run both orderings), verbosity bias
  (rubric rewards concision), self-preference (different family), leniency drift
  (seeded "trap" cases with known-low scores — if the judge passes them, the
  *judge* is broken, not the candidate).

### 3.3 Judge ↔ human calibration

A ~100-case human calibration set anchors the judge. Before any judge prompt is
used in CI we require **Cohen's κ ≥ 0.80** on the decision verdict against the
human panel, and re-validate on every judge-prompt change. *The judge is trusted
only to the extent it agrees with people.*

### 3.4 Statistical gates, not point estimates

Rare-but-costly rates (FAR, false-fraud-flag) are gated on the **Wilson score
upper bound** at 95% confidence, never the raw fraction — "0 in 40 → 0%" is
consistent with a true 7% rate. Each gated stratum has a **pre-computed sample
size** (e.g. ≥ 300 true-Deny/Escalate cases for FAR); an under-powered stratum
fails the eval *setup* before the model runs, so a gate can never "pass" by being
under-powered.

---

## 4. Image-classifier drift monitoring

A frozen golden set says nothing about *next month's* photos — new device models,
sensors, and lighting shift the input distribution, and a VLM that was 92%
accurate can silently degrade. The dangerous direction is
**over-confident-and-wrong**, which directly inflates FAR.

```
                       PRODUCTION IMAGE STREAM
   ┌──────────┬───────────────┬───────────────┬──────────────┐
   ▼          ▼               ▼               ▼              ▼
 DATA DRIFT  PREDICTION DRIFT  CONFIDENCE DRIFT  CONCEPT DRIFT  HUMAN RELABEL
 (inputs)    (class balance)   (score dist)      (input→label)  (sampled)
 embedding   class-mix PSI/χ²  conf-hist KL      acc on          low-conf +
 PSI vs ref  vs baseline       vs baseline       relabelled      overturns +
   └──────────┴───────┬────────┴────────────────┘ sample         random/class
                      ▼                                           │
              ALERTING + DASHBOARDS ◀───────── ground-truth refresh┘
                      │ threshold breach → retrain / prompt-update trigger
```

| Signal | Warn | Alert / act | Action |
|---|---|---|---|
| Input PSI (any feature) | > 0.2 | > 0.25 | Pull fresh labels for the affected slice |
| Prediction class-mix dev. | sustained 1σ | sustained 2σ | Relabel sweep; check data pipeline |
| Sampled per-class accuracy | drop > 3pp | drop > 5pp | **Retraining / prompt-update trigger** |
| Confidence-dist KL | rising | breach | Re-check calibration; tighten escalation |
| **FAR on relabelled prod** | any rise | Wilson-UB > 0.02 | **Immediate:** tighten thresholds + page model team |

- **Confidence drift typically precedes accuracy drift** — it buys lead time.
- The **human-review relabel loop** oversamples the low-confidence band, treats
  every overturned decision as a free high-value label, and keeps a small random
  stratum for an unbiased accuracy estimate.
- A drift trigger opens a candidate that must pass the **full §3 CI gate** on a
  refreshed golden set, then go shadow → canary → ramp. Drift detection and the
  regression gate are the *same quality bar applied continuously.*

---

## 5. Observability stack

Evals tell you *whether* the system is good; observability tells you *why* a
specific claim went the way it did.

- **Tracing.** Each claim is one distributed trace; every state-machine stage,
  LLM/VLM call, retrieval, and tool call is a span. Instrumented with
  **OpenTelemetry** (vendor-neutral) → **Langfuse** (self-hostable, LLM-native;
  LangSmith equivalent). Each span records prompt + rendered context + raw output,
  model + version, retrieved `clause_id`s + scores, the damage report, and the
  final `DecisionOutput` with cited clauses + `pinned_versions`.
- **Replayable & auditable.** Any decision is fully replayable under its pinned
  versions — for a disputed denial we show *exactly which clause, at which
  version,* drove it. This is a compliance requirement, not a nicety.
- **Online vs. offline.** Offline = the CI gate on the frozen golden set. Online =
  a continuous sampled judge on live traffic, while **deterministic checks run on
  100% of traffic** (citation-validity, warranty-clock recomputation,
  subjective-auto-deny detection, latency, cost).
- **Dashboards, three audiences.** Quality (confusion matrix, FAR/FDR,
  faithfulness, drift); Reliability/cost (p50/p95 latency per stage, $/claim);
  Business/ops (containment rate, escalation volume vs. staffed capacity).
  Asymmetric-cost metrics page; everything else goes to channels, with the
  offending trace IDs attached.

---

## 6. Evaluating the conversational clarification loop

The conversational layer added two **advisory LLM seams** — `classify_issue`
(slot-filling) and `compose_agent_message`/`append_agent_turn` (NL phrasing) —
wired through a new `advance_claim` funnel. Because these seams are advisory and
cosmetic rather than verdict-bearing, their eval dimensions are distinct from the
decision-engine metrics above. The key invariant is that **perception ≠
adjudication**: no output of either seam can change `decision.decision`; it is
set exclusively by the deterministic `decide()` engine.

### 6.1 Slot-filling extraction quality (`classify_issue`)

`classify_issue(transcript) -> Issue` maps free-text conversation to a structured
`{component, symptom, claimed_cause, install_env}` dict using the cheap LLM tier
(`smart=False`, `max_repairs=2`). Eval dimensions:

| Dimension | What we measure | How |
|---|---|---|
| **Component extraction F1** | Does the correct `ComponentEnum` member emerge from natural-language descriptions? | Golden transcript set with human-labelled component ground truth; macro F1 across all enum values |
| **`unknown` discipline** | When the component is genuinely ambiguous or absent, does the model emit `unknown` rather than guessing? | Ambiguous-input slice of the golden set; any non-`unknown` output = false precision |
| **Symptom recall** | Is the symptom string useful (non-empty, relevant) when the customer described one? | Spot-check rubric; an empty symptom on a clearly-described issue = miss |
| **Slot-fill stability** | Does `merge_issue` preserve a previously-filled slot when a follow-up turn adds no new information? | Regression tests: later `unknown`/empty output must not clobber a good prior value |

Slot-filling quality is harder to auto-grade than a binary verdict — it depends on
linguistic paraphrase. The recommended approach is a **non-Claude LLM judge**
(same independence principle as §3.1) scoring extraction quality on a 3-point
rubric (correct / partially-correct / wrong), anchored on a human-calibrated
golden set (Cohen's κ ≥ 0.80 against the human panel).

### 6.2 Clarification quality (`compose_agent_message` / `append_agent_turn`)

When `decide()` emits `NEEDS_MORE_INFO`, `compose_agent_message` makes a single
cheap-tier LLM call to turn `decision.missing_or_blocking` into one short,
friendly clarifying question. Eval dimensions:

| Dimension | What we measure |
|---|---|
| **Relevance** | Does the question target the actual missing slot, not a tangent? |
| **Single-question discipline** | Does the agent ask exactly one question (rubric: 0 = multiple questions or none; 1 = single focused question)? |
| **Non-jargon phrasing** | Is the question legible to a non-technical customer (no enum names, no clause IDs)? |
| **Terminal verdict phrasing** | For `APPROVED`/`DENIED`/`ESCALATED`, does the bubble accurately convey the outcome in plain language? |

Clarification and phrasing quality are inherently generative and cannot be
auto-graded by a deterministic harness. The methodology is an **LLM-as-judge +
human spot-check** cadence — the same approach the broader eval framework uses for
faithfulness/groundedness (§3). The judge receives the `missing_or_blocking` list,
the transcript, and the generated question, then scores relevance and
single-question discipline; human reviewers sample ≥10% of judge-scored cases per
evaluation run to detect drift.

### 6.3 Fail-closed behavior under bad/blank/malformed input

The seams are designed to degrade deterministically rather than auto-advance. These
behaviors are covered by **regression tests** in the 409-test suite (added as part
of this feature):

| Scenario | Expected behavior | Tested |
|---|---|---|
| `classify_issue` returns malformed JSON / repair loop exhausts `StructuredOutputError` | Returns `{component: UNKNOWN, symptom: ""}` — caller stays `NEEDS_MORE_INFO` | `tests/test_intake.py` |
| Blank or whitespace-only slot values | Stripped to empty string; treated as absent — never clears the INTAKE gate | `tests/test_intake.py` |
| `compose_agent_message` LLM failure | Deterministic fallback: `"To continue, I need: " + missing_or_blocking` | `tests/test_converse.py` |
| Blank opening message → no component/symptom | `classify_issue` returns `unknown`; orchestrator stays `NEEDS_MORE_INFO`; no auto-advance | `tests/test_orchestrator.py` |

These are gated the same way as the §6 invariants below — any regression is a CI
hard fail.

### 6.4 Image re-request flow

A device photo is now **mandatory for every claim** — the dialogue always requests
a photo (entering `phase=AWAITING_IMAGE`) after slot collection completes, before
the claim can reach `phase=READY` and proceed to adjudication. `READY` (and
therefore the async worker's verdict) is unreachable without at least one
acceptable device photo. If the customer declines or cannot provide a photo, the
claim **ESCALATES to a human** (policy §4 requires visual evidence; the agent
cannot auto-adjudicate without it) — an explicit decline escalates immediately, and
repeated non-progress answer attempts escalate at STALL_LIMIT, so every
answer-attempt path terminates. (A user who only asks questions is intentionally
re-asked for the photo rather than escalated.)

When a submitted image returns `needs_reupload` or `rejected` from the validator,
the `/images` non-`ok` branch appends a **deterministic** (no LLM call) assistant
turn asking for a clearer photo. Eval dimensions:

- The turn content references both the failure reason (`report.status` /
  `error_reason`) and the `expected_subject`, so the customer knows what to
  resubmit.
- The verdict (`decision.decision`) is **unchanged** — no re-run is triggered on
  bad-image paths.
- After a successful re-upload, `advance_claim` runs and `classify_issue` is
  guarded from re-firing if the issue is already complete (`is_issue_complete`).

These are deterministic paths and are fully covered by the regression suite.

### 6.5 Invariant preservation: perception ≠ adjudication

The architectural firewall (§2.4 / ARCHITECTURE.md §9) holds end-to-end:

- **`classify_issue` is slot-filling only** — its output feeds `merge_issue`
  which feeds `classified_issue`; the INTAKE gate (`orchestrator.py` stage 1) then
  decides whether to short-circuit to `NEEDS_MORE_INFO`. The LLM never sets the
  verdict.
- **`compose_agent_message` is cosmetic only** — it receives the
  *already-decided* `DecisionOutput` and only rephrases it. Terminal verdict bubbles
  are **deterministically prefixed** with the real verdict label
  (`f"{verdict_label} — {phrasing}"`), so even a hallucinating phrasing model
  cannot misstate the outcome in the transcript. The `DecisionOutput` and the
  decision panel remain authoritative.
- The eval gate for this invariant: **any test that shows an LLM output setting
  `state["decision"].decision` is an immediate hard fail.** Currently enforced by
  the integration tests in `tests/test_orchestrator.py`.

---

## 7. Dialogue and worker observability metrics (v2 re-engineering)

The v2 re-engineering adds a conversational intake loop (`app/agent/dialogue.py`)
and a durable async worker (`app/worker/processor.py`). Their quality dimensions
are distinct from the adjudication-core metrics in §2–5, because the dialogue
agent is **advisory and perception-only** — its output feeds slot accumulation,
not verdicts. The eval philosophy from §3.1 still applies: the judge must be
independent of the model under test.

### 7.1 Slot-fill extraction accuracy

`extract_slots(transcript)` runs two cheap-tier LLM calls (issue via
`classify_issue`; identity via `_extract_identity`) and merges the results onto
the running `SlotRecord`. Eval dimensions:

The identity slots are primarily a **P0 demo concern**. Because the take-home
prototype has no real authenticated customer account or product catalog, it asks
for order / serial / email and resolves those fields against fixture-backed
entitlement records. In production, the customer would normally be logged in and
would select the registered product/application before chat; that selection
would provide the entitlement snapshot, so dialogue evals would shift away from
identifier extraction and toward claim-specific evidence collection.

| Metric | Definition | Target | How measured |
|---|---|---|---|
| **Per-slot extraction F1** | For each slot (`component`, `order_id`, `serial`, `email`, `claimed_cause`, `install_env`, `plan_id`): precision and recall vs. human-labelled golden transcripts. (`order_id` is the order number from the receipt/order confirmation — not a "policy number"; `plan_id` is the optional extended protection-plan number.) | Macro F1 ≥ 0.85/slot | Non-Claude judge scoring on a golden transcript set with human ground truth per slot |
| **Component-to-UNKNOWN discipline** | When the component is genuinely ambiguous, does the model emit UNKNOWN rather than guess a wrong enum value? | Precision on UNKNOWN ≥ 0.95 on ambiguous-input slice | Ambiguous slice of the golden set; any non-UNKNOWN is false precision |
| **Slot-fill stability** | Does `merge_slots` preserve a previously-filled slot when a follow-up turn adds no new information? | 0 regressions | Regression tests: a later `unknown`/empty extraction must never clobber a good prior value |
| **Fail-closed on malformed extraction** | When `classify_issue` or `_extract_identity` exhaust the repair loop, does the caller stay `COLLECTING` (not advance)? | 1.00 | Deterministic assertion in `tests/test_dialogue.py` |

### 7.2 Turns-to-completion

| Metric | Definition | Target |
|---|---|---|
| **Mean turns to READY** | Number of user turns from `CLAIM_OPENED` to `phase=READY` on the pure-chat path. | Baseline on golden set; alert on sustained increase above the new baseline |
| **Question-repeat rate** | Fraction of agent turns that ask for a slot already filled in `SlotRecord`. | **0** (hard invariant; enforced by `next_question()`) |
| **Stall→ESCALATED rate** | Fraction of chat claims that hit the `STALL_LIMIT = 3` nonprogress guard and escalate. | Baseline; high rate indicates extraction or question-phrasing failures |

> **Baseline note (photo-mandatory change).** A device photo upload is now a
> mandatory step on **every** claim — the dialogue always transitions through
> `phase=AWAITING_IMAGE` before `READY`. This increases the minimum turn count
> relative to the pre-photo baseline by the photo-request/upload exchange. The
> "Mean turns to READY" target should be **re-baselined** on the golden set after
> this change; the alert threshold for a sustained increase must be measured against
> the new baseline, not the old one.

The question-repeat rate target of 0 is an **architectural invariant**, not a
soft goal. `next_question()` returns the highest-priority slot from
`missing_required_slots()`, which only yields slots that are not yet filled in
`SlotRecord`. Repeating a question is impossible by construction; a non-zero rate
would indicate a `merge_slots` bug and is a **CI hard fail**.

### 7.3 Worker / async-processing observability

| Metric | Definition | Target | How measured |
|---|---|---|---|
| **Processing latency (p50 / p95)** | Wall time from `PROCESSING_ENQUEUED` event to `DECISION_RENDERED` event in the log. | p50 ≤ 20 s; p95 ≤ 60 s | Derive from event timestamps in the JSONL log; emit to OTel |
| **Queue depth** | Number of claim ids in `_in_flight` at any instant. | Baseline; alert on sustained growth | Emitted as a gauge from `worker_loop` |
| **Retry rate** | Fraction of `process_claim` calls that required at least one retry before success. | < 5% under normal conditions | Counter incremented per retry in `_adjudicate_with_retry` |
| **Fail-closed ESCALATED rate (worker)** | Fraction of `process_claim` calls that exhausted all retries and synthesized a fail-closed ESCALATED decision. | < 0.5%; page on any breach | Counter + alert; each occurrence logged at ERROR level with `exc_info` |
| **Recovery-after-crash** | On restart, fraction of interrupted claims (phase=PROCESSING, no decision) successfully re-enqueued and resolved. | 1.00 | Integration test: enqueue → kill process → restart → assert RESOLVED |
| **Idempotency violations** | Fraction of `process_claim` calls on a claim that already had a rendered decision that produced a second `DECISION_RENDERED` event. | **0** (terminal-check is a hard invariant) | Assertion in integration tests; scan log for duplicate `DECISION_RENDERED` events |

### 7.4 LLM-as-judge for the dialogue layer

The dialogue agent has two LLM seams: slot extraction (§7.1) and agent-message
phrasing (the `agent_message` field of `DialogueTurnResult`). Because neither
seam has verdict authority, the judge criteria differ from the adjudication-core
eval:

- **Slot extraction** — score against human-labelled golden transcripts using a
  non-Claude judge on a 3-point rubric (correct / partially-correct / wrong).
  Same independence principle as §3.1: the judge must be from a different model
  family than the extractor. Calibrate to Cohen's κ ≥ 0.80 against a human panel
  before use in CI.
- **Agent-message quality** — judge receives the `SlotRecord` + `missing_required_slots` list + the generated question; scores (a) whether the question targets the correct missing slot, (b) whether it asks exactly one question, (c) whether it is legible to a non-technical customer. Human reviewers sample ≥ 10% of judge-scored cases per eval run to detect drift.
- **Verdict firewall invariant** — any test that shows a dialogue-layer LLM output altering `decision.decision` is an **immediate CI hard fail**. This invariant is also enforced by the integration tests in `tests/test_dialogue.py` and the worker tests.

### 7.5 Recovery-after-crash test protocol

The "persisted enqueue + process death = stuck forever" failure mode is the most
dangerous durability gap in the P0 design. The recovery gate:

1. Submit a chat claim through to `phase=PROCESSING` (worker running).
2. Kill the process mid-processing (before `DECISION_RENDERED`).
3. Restart the app; `recover_pending()` fires in the lifespan.
4. Assert: the claim reaches `phase=RESOLVED` with a valid `DecisionOutput`.
5. Assert: exactly **one** `DECISION_RENDERED` event appears in the `.jsonl` log
   (idempotency check — no double-render).

This is run as an **integration test** (not mocked) against a real temp-dir event
store. It is a CI gate — a failure blocks deploy.

---

## 8. What the prototype already asserts today

The eval *philosophy* above is not aspirational hand-waving — the P0 test suite
already encodes the load-bearing correctness invariants
as executable assertions:

| Invariant (from the eval design) | Where it's tested today |
|---|---|
| Cite-or-abstain — never invent a clause below threshold | `tests/test_rag.py` |
| Cracked-touchscreen does **not** auto-approve (the baseline draft marquee bug) | `tests/test_decision.py` |
| Objective-only auto-DENY; subjective exclusions → ESCALATE | `tests/test_decision.py` |
| Warranty clock = `min(activation+24mo, mfg+26mo)`, never receipt-driven | `tests/test_decision.py` |
| Blurry / invalid image → `needs_reupload`/`rejected`, no report | `tests/test_vision.py` |
| No-RAG-context → `NEEDS_MORE_INFO`, never a guess | `tests/test_orchestrator.py` |
| `classify_issue` repair-loop exhaustion → unknown/empty Issue, stays `NEEDS_MORE_INFO` | `tests/test_intake.py` |
| `unknown`/empty extracted slot never clobbers a good prior value (`merge_issue`) | `tests/test_intake.py` |
| `compose_agent_message` LLM failure → deterministic fallback, no exception | `tests/test_converse.py` |
| Terminal verdict bubble deterministically prefixed with real verdict label | `tests/test_converse.py` |
| `/images` non-`ok` path appends ask-for-better-photo turn; verdict unchanged | `tests/test_api.py` |

These are the same assertions that become **hard CI gates** in §3 — the prototype
ships the seed of its own regression suite.

---

## 9. The production feedback loop

```
 production traffic ─▶ traces (OTel/Langfuse) ─▶ online eval + drift + human dispositions
        ▲                                                   │
        │                                                   ▼
   deploy (capacity-aware ramp)         flagged cases ─▶ human relabel & disposition
        ▲                                                   │
        │                                                   ▼
   CI gate (§3) ◀──── refreshed, re-powered golden set ◀─── new labels + edge cases + red-team
```

Production failures become new golden cases and new edge-case assertions; the
refreshed set raises the CI bar; the next deploy is held to it. **Cold-start is
governed by this same loop** — autonomy is allowed to grow only when FAR and the
other safety gates stay green on live traffic *and* reviewer-capacity utilization
stays below 1.0 (you cannot escalate more than you can staff). A breach of any
safety gate is a halt-ramp / roll-back-autonomy signal.
