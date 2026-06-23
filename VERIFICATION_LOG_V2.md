# ARCHITECTURE_V2 — Verification Log

_Record of the Codex thorough-check rounds verifying ARCHITECTURE_V2.md against the v1 audit (ARCHITECTURE.md §9.2 FP1–20 and §10.2). This log intentionally contains historical/superseded identifiers (e.g. earlier clause ids, prior wording) because it documents the review dialogue; the canonical architecture in ARCHITECTURE_V2.md is kept clean of them._

> Note: the canonical architecture document has since been promoted to **ARCHITECTURE.md**; this log retains the historical "ARCHITECTURE_V2.md" name from the review period.

## v2 Verification Log

_This document was verified against the v1 audit (ARCHITECTURE.md §9.2 FP1–FP20 and §10.2 remaining problems) by Codex, looping until satisfied. The dialogue is recorded here._

### Round 1 — Codex thorough check: **NOT SATISFIED**

Codex confirmed **all 20 failure points and 16 remaining problems are substantively addressed**, and Walkthrough B (corrosion → ESCALATED) is correct — but found 5 issues that survived first authoring (cross-section drift + one policy-correctness gap):

1. **[blocker] §10/§5 — Walkthrough A still approved a fall-caused housing crack from a photo.** A drop is accidental/customer-caused damage, not a covered defect under Normal Use.
2. **[blocker] §2.6/§5.2/§5.4/§6.7/§8.7 — `cosmetic_only` was both a subjective never-auto-deny exclusion and an objective auto-deny fact.** Contradictory across sections.
3. **[major] §4.4/§4.6 vs §2.2 — version pinning at `DECISION` but `POLICY_LOOKUP` needs the pinned `policy_version` earlier.**
4. **[major] §5.4/§5.5 — `lightning_no_protector` passed to `auto_deny()` but absent from `OBJECTIVE_DENY_FACTS`.**
5. **[minor] §7.3 — `FRAUD_CORRELATION` runs before `IMAGE_VALIDATION` but its product/model match needs validator output.**

### Round 1 — Fixes applied

1. **Cause-gating (new rule R8a + §5.5a).** A housing `structural_crack` is covered only as a *material/workmanship defect*, never accidental breakage. "Screen cracked when it fell" now routes through `NORMAL_USE_ATTESTATION` + cause analysis → **DENIED** (accidental cause established) or **NEEDS_MORE_INFO/ESCALATED** (cause not establishable) — never auto-approved. Walkthrough A corrected.
2. **`cosmetic_only` is canonically a subjective visual exclusion** that ESCALATES (never auto-denies); removed from every objective-deny set. Consistent across §2.6/§5.2/§5.4/§5.5/§6.7/§8.7/§10.
3. **Version pinning moved to `ENTITLEMENT_CHECK`** (adjudication start, before `POLICY_LOOKUP`); `POLICY_LOOKUP`, `DECISION`, and `FULFILLMENT` all read the pinned set. §1/§2.2/§3/§4 made consistent.
4. **`lightning_no_protector (registry-proven)`** is now an objective-deny fact *only* when the registry proves no approved protector; otherwise → ESCALATED (fail-closed). §5.4/§5.5 consistent.
5. **Two-phase fraud:** Phase 1 provenance/pre-fraud scoring at `FRAUD_CORRELATION` (pre-vision); Phase 2 product/model-visual-match finalization at `CROSS_REFERENCE` (post-vision). §2/§7/§10 consistent.

### Round 2 — Codex thorough check: **NOT SATISFIED** (3 residual issues)

Codex confirmed the round-1 fixes held (Walkthrough A no longer approves the fall crack; `cosmetic_only` consistently subjective; `lightning_no_protector` objective-with-registry-proof; two-phase fraud correct; Walkthrough B correct). 3 residual issues (2 major, 1 minor):

1. **[major] §1.3 — leftover "`DECISION` pins versions"** contradicting the corrected pin-at-`ENTITLEMENT_CHECK` ordering.
2. **[major] §4.3/§4.4/§10 — the accidental-damage denial had no valid citation.** Its basis is the General Scope/"Normal Use" clause ("material defects in workmanship and materials under Normal Use"), which was absent from the clause store — so Walkthrough A cited only the housing clause, which alone points *toward* coverage.
3. **[minor] §9.3 — "Objective-Deny Correctness" metric referenced a stale "four objective facts" subset** instead of the canonical §5.4 `OBJECTIVE_DENY_FACTS`.

### Round 2 — Fixes applied

1. **§1 corrected**: `DECISION` reads/decides under the already-pinned `{policy_version, rule_table_version, snapshot_version}` (pinned at `ENTITLEMENT_CHECK`, before `POLICY_LOOKUP`).
2. **`gen.scope` and the `gen.normal_use.*` bullet clauses added** to the §4.3 clause store as separate exact-substring clauses (the Normal-Use definition is split into `gen.normal_use.temp`/`install`/`power`, each a true verbatim substring of the policy), all always included in the POLICY_LOOKUP candidate set; `gen.scope` (the exact Scope sentence) is now the **controlling citation** for accidental-damage denials across R8a, §5.5a, §5.9, and Walkthrough A (the housing clause alone is insufficient).
3. **§9.3 metric** now references the canonical §5.4 `OBJECTIVE_DENY_FACTS` set.

### Round 3 — Codex thorough check: **NOT SATISFIED** (3 consistency-drift issues)

Round-2 fixes confirmed held. 3 residual issues, all consistency drift introduced by the prior fixes:

1. **[major] §0.5/§3.5/§8.7/§9.3/§10.3 — the `OBJECTIVE_DENY_FACTS` set was described with inconsistent counts/members** ("four"/"eight"/"nine"; `counterfeit_serial` omitted) vs the canonical §5.4 enumeration.
2. **[major] §4.3 — `gen.scope_normal_use` concatenated Scope + Normal-Use bullets**, so it was not an exact verbatim substring (broke cite-or-abstain).
3. **[minor] §2.3 vs §8.4 — adjudication routing** unconditionally Opus in §2.3 vs difficulty-routed in §8.4.

### Round 3 — Fixes applied

1. **All prose now references the canonical §5.4 `OBJECTIVE_DENY_FACTS` set** (or copies its full exact list) — no section restates a partial subset or a hardcoded count, breaking the drift cycle.
2. **Split into exact-substring clauses**: `gen.scope` (the verbatim Scope sentence) + the `gen.normal_use.*` bullet clauses (verbatim Normal-Use bullets, one clause per bullet); the accidental-damage denial cites `gen.scope` as the controlling basis (R8a/§5.5a/§5.9/Walkthrough A). Verbatim-citation guarantee restored.
3. **§2.3 adjudication routing made difficulty-routed** (Sonnet standard, Opus for hard cases), consistent with §8.4.

### Round 4 — Codex thorough check: **NOT SATISFIED** (4 residual nits)

Codex confirmed both walkthrough OUTCOMES are policy-correct (A → DENIED via `gen.scope`; B → ESCALATED). 4 residual issues (2 major, 2 minor), all citation/consistency drift from prior fixes:

1. **[major] §1.2 — `OBJECTIVE_DENY_FACTS` still stated as a partial subset** in the first-principles list (omitting `counterfeit_serial`/`sheath_cut`/`fire`/`accidental_damage`/`lightning_no_protector`).
2. **[major] §4.3 — `gen.normal_use_defined` joined three bullets with ` · `**, so it was not a single exact substring.
3. **[minor] §2.5/§5.8/§10.1 — several sections still said "Opus tier authors `AdjudicationEvidence`"** vs the now-difficulty-routed §8.4.
4. **[minor] §10.3 — Walkthrough B quoted the environmental exclusion non-verbatim** (single quotes / truncation).

### Round 4 — Fixes applied (exhaustive grep-based sweep)

1. The first-principles bullet now **references the canonical §5.4 `OBJECTIVE_DENY_FACTS` set** instead of a closed partial list.
2. **Normal-Use definition split into three exact-substring clauses** `gen.normal_use.temp` / `gen.normal_use.install` / `gen.normal_use.power`; all 7 references updated; each clause `text` is now a true verbatim substring.
3. **All four "Opus tier authors AdjudicationEvidence" mentions** (§2.5 ×2, §5.8, §10.1 diagram) changed to "the routed adjudication tier (Sonnet/Opus by difficulty, §8.4)".
4. **Walkthrough B now quotes `excl.environmental` verbatim** (matching the §4.3 clause-store text, with `"Acts of God"` and the lightning parenthetical).

### Round 5 — Codex thorough check: **NOT SATISFIED** (2 cosmetic nits)

Both walkthrough outcomes and all FP/remaining-problem remediations confirmed. 2 minor issues:
1. **[minor] §5.2** — the exclusion rule tables labeled a column "Cited clause (verbatim)" while G2/G4/G5 used ellipsized (`…`) environmental-clause quotes.
2. **[minor] §11** — the in-document verification log itself contained superseded identifiers (`gen.normal_use_defined`, `gen.scope_normal_use`, "Opus tier authors", old count wording), violating a document-wide grep-clean invariant.

### Round 5 — Fixes applied
1. **§5.2 tables** relabeled to "Cited clause (id; verbatim text in §4.3)"; G2/G4/G5 now cite `excl.environmental` (§4.3) by id rather than an abbreviated quote.
2. **Verification log moved out of `ARCHITECTURE_V2.md`** into this standalone `VERIFICATION_LOG_V2.md`, so the canonical architecture document is free of historical/superseded identifiers while the full review dialogue is preserved here.

### Round 6 — Codex thorough check: **SATISFIED** ✅

> **V2 VERDICT: SATISFIED.** "No blocking, major, or minor correctness issues found. The two round-5 nits are resolved, the canonical V2 file is grep-clean for the superseded identifiers, both walkthroughs are policy-correct as specified, and the coverage matrix still genuinely remediates all 20 v1 failure points plus all 16 remaining problems without reintroducing a do-not-regress bug." — Codex

**Verification loop complete after 6 rounds:** R1 (5 issues: 2 blocker) → R2 (3) → R3 (3) → R4 (4) → R5 (2 minor) → **R6 (SATISFIED)**. ARCHITECTURE_V2.md is the canonical, internally-consistent architecture; it remediates every v1 failure point (FP1–20) and every §10 remaining problem, verified by an independent (non-Claude) reviewer.
