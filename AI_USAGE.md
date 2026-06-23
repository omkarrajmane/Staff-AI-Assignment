# AI Tool Usage — VoltEdge Warranty Agent

The brief asks two things: **where AI accelerated the work**, and **where I
overrode it to protect the design**. This is the honest accounting. The key
decisions are documented in [`VERIFICATION_LOG_V2.md`](VERIFICATION_LOG_V2.md).

---

## 1. The workflow

I used AI as a **team, not autocomplete.** Claude (Opus) was the architect and
implementer; **Codex ran as an adversarial critic** that repeatedly tried to
break the design. Author and critic were kept as **different models in separate
passes** — the same independence principle the eval framework applies to the LLM
judge (`EVALS.md` §3.1): a model should not grade its own work in its own context.

The final sign-off is in
[`VERIFICATION_LOG_V2.md`](VERIFICATION_LOG_V2.md): a v1 critique that surfaced a
cluster of correctness bugs, then a clean v2 rewrite re-attacked across 6 rounds
until **SATISFIED**.

> **Process note (not elaborated here):** coding was delegated to specialized
> sub-agents per stage, and each stage's output was put through a Codex review
> loop that iterated until Codex was satisfied. Same author/critic split, applied
> at the implementation level.

---

## 2. Where AI accelerated development

- **Architecture at depth.** `ARCHITECTURE.md` — nine subsystems, a canonical
  state machine, a typed predicate table, full evals — was AI-authored,
  critic-hardened, and kept internally consistent inside a 2-day budget.
- **Prototype scaffolding.** FastAPI app, one-command Docker setup, typed Pydantic
  schemas, and the LLM client layer were AI-scaffolded, freeing human attention for
  the decision logic and failure modes.
- **Test generation.** The suite was largely AI-drafted from the architecture's
  edge-case list, then human-reviewed — the cases the architecture *describes*
  became executable assertions almost for free.
- **Adversarial review I couldn't do alone.** A single author is blind to their own
  assumptions; Codex as a dedicated failure-hunter caught bugs I'd have shipped (§3).

---

## 3. Where I overrode AI / directed the design

The most valuable AI contribution was catching defects; the most valuable *human*
contribution was the judgment AI doesn't have — on architecture, scope, and what to
trust.

### Design decisions I made and held

- **Two separate state machines.** The **conversation** (slot-filling, asking the
  customer for what's missing) and the **decision-making** are deliberately *distinct*
  state machines. Conflating them is how a chatbot ends up "deciding" mid-sentence.
  Keeping them separate is what lets the verdict stay deterministic and auditable.
- **Correctness over latency in the decision path.** From real-life experience, it
  is fine to tell a customer to **wait** for a warranty verdict — what is not fine is
  a fast wrong answer. The decision process is allowed to be slow (full-policy
  retrieval, escalation to a human on uncertainty) rather than optimized for response
  time. Latency was traded away on purpose, only in the adjudication path.
- **Filter AI-generated / tampered images via metadata** *(designed, architecture-only).*
  My idea: catch AI-generated or doctored photos using provenance signals (EXIF,
  recompression, generation markers) read from the **sealed raw artifact before**
  sanitization — strip metadata first and you destroy the very signal fraud detection
  needs. **Provenance before sanitize.** In P0 the prototype does only image
  *quality* gating + subject classification; the provenance/anti-fraud path is
  specified in `ARCHITECTURE.md` §6.4/§7 and stubbed in code, not built.
- **Deterministic verdict firewall.** Models emit advisory evidence; a deterministic
  engine renders the decision. Non-negotiable — it's what makes outcomes reproducible.
  No amount of model fluency was allowed to erode it.

### v1 defects the critic surfaced → the v2 correction

| v1 defect | Why it was wrong | v2 correction |
| --- | --- | --- |
| Generic `structural_crack → covered` | A crack on a touchscreen isn't covered there; the clause lives under External Housing | Component resolved from **evidence, not the user's words**; full-policy retrieval |
| Fabricated clause RAG happily cited | An ungrounded clause is a liability in a quasi-legal decision | **Cite-or-abstain**: quote a verbatim clause or abstain |
| Warranty clock from receipt | A forgeable receipt could mint coverage | Clock = `min(activation+24mo, mfg+26mo)` from the registry, never the receipt |
| Auto-deny on subjective visual exclusions | A compressed photo can't reliably make that call | Objective facts auto-deny; subjective exclusions **escalate to a human** |
| Fake-precision VLM "measurements" | A VLM can't measure mm from one uncalibrated photo | Ordinal, uncertainty-tagged findings only |

The registry in the prototype is intentionally fixture-backed. In a real product,
entitlement proof would usually be established before chat: the customer logs in,
selects the affected registered product/application, and the backend attaches the
registry snapshot. The chat then collects claim evidence, not proof that the
customer owns a covered device.

### Where I overrode the *critic*, not just the draft

- **Scope discipline.** Codex pushed for fuller registry / anti-fraud / fulfillment
  subsystems. I declined — the brief grades judgment over volume, so I built the P0
  core loop and left the rest architecture-only with honest stubs.
- **Resisting RAG over-engineering.** The instinct (mine and the model's) toward
  graph/semantic-top-k retrieval was overridden for **full-policy retrieval** — the
  policy is tiny and bounded, and top-k adds recall risk for no benefit.

---

## 4. Honest accounting

AI compressed roughly a week of work into the 2-day budget, and the adversarial-critic
loop produced a more correct design than I'd have reached solo. What AI did *not*
replace was judgment on scope, the perception/adjudication firewall, the two-state-machine
split, and the simple-retrieval call — on each, the model's default tendency (do more,
sound authoritative, reach for the fancy tool) was the wrong call, and a human overrode it.
