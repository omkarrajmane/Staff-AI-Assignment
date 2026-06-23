"""Conversational message composer (ARCHITECTURE.md §2 / spec Component 3).

Advisory / cosmetic seam only — never changes a verdict. The deterministic
`decide()` engine + `DecisionOutput` remain authoritative.

Public API
----------
compose_agent_message(state: ClaimState) -> str
    Makes one cheap-tier LLM call and returns a natural-language bubble.
    Fail-closed: on any exception returns a deterministic template.

append_agent_turn(state: ClaimState) -> None
    Calls compose_agent_message and appends {"role": "assistant", "content": msg}
    to state["transcript"]. Creates the list if absent. Appends nothing if msg == "".
"""

import re

import app.llm.openrouter_client as llm

from app.safety.injection import scrub_user_input
from app.schemas.adjudication import DecisionOutput
from app.schemas.enums import ComponentEnum, DecisionVerdict
from app.schemas.state import ClaimState, Message


# ---------------------------------------------------------------------------
# PRODUCT GROUNDING (FIX #1 — the "TV" confabulation root cause)
# ---------------------------------------------------------------------------
# WHY THIS EXISTS: the cheap-tier composer was previously sent ZERO product
# context — just "You are a friendly warranty-claims assistant" plus the RAW
# internal slot label (e.g. "guided_test_pattern (DIAGNOSTIC_CAPTURE)") and the
# last few transcript turns. With nothing naming the product, the model filled the
# device-shaped blank from its training prior: "test pattern / dead pixels / solid
# colour background" maps to a TV, so it confabulated a concrete TV procedure
# ("run the built-in picture test", "while the TV is turned on"). Injecting an
# explicit product anchor + a hard prohibition on inventing a device type closes
# that gap: the model can only refer to the product as "your VoltEdge device" or by
# the affected component, never as a TV/phone/tablet/monitor/laptop.
_PRODUCT_GROUNDING = (
    "PRODUCT CONTEXT (authoritative — do not contradict): the customer's product is "
    "a VoltEdge hardware device. Its components are the main logic board, the LED "
    "display / touchscreen, the charging cable / connector, the external housing, "
    "the battery, and internal boards. "
    "You must NOT name, assume, or imply any product type or brand that is not stated "
    "here — in particular do NOT call it a TV, phone, tablet, monitor, or laptop, and "
    "do not invent procedures specific to such devices. If you need to refer to the "
    "product, say \"your VoltEdge device\" or name the affected component exactly as "
    "given below. Do not describe how to operate any device you were not told about."
)

# Human-readable label per component (FIX #1). Used so the prompt can name the
# affected part in plain customer language instead of the raw enum value. EVERY
# ComponentEnum member is covered so _component_label can never KeyError; UNKNOWN
# (and any future member) falls back to the generic "your VoltEdge device".
_COMPONENT_LABELS: dict[ComponentEnum, str] = {
    ComponentEnum.MAIN_LOGIC_BOARD: "the main logic board",
    ComponentEnum.LED_DISPLAY_TOUCHSCREEN: "the LED display / touchscreen",
    ComponentEnum.CHARGING_CABLE_CONNECTOR: "the charging cable / connector",
    ComponentEnum.EXTERNAL_HOUSING: "the external housing",
    ComponentEnum.BATTERY: "the battery",
    ComponentEnum.INTERNAL_BOARD: "an internal board",
    ComponentEnum.PORT_CONNECTOR: "the port / connector",
    ComponentEnum.ACCESSORY: "the accessory",
    ComponentEnum.UNKNOWN: "your VoltEdge device",
}


def _component_label(decision: DecisionOutput) -> str:
    """Return the human label for the decision's component, falling back to the
    generic 'your VoltEdge device' for UNKNOWN / unrecognized components."""
    component = getattr(decision, "component", None)
    return _COMPONENT_LABELS.get(component, "your VoltEdge device")


# Substring → plain-language translations for the engine's internal slot labels
# (FIX #1). The engine emits jargon like "guided_test_pattern (DIAGNOSTIC_CAPTURE)"
# in ``missing_or_blocking``; that raw label must NEVER reach the model (it is part
# of what seeded the TV confabulation). We translate KNOWN substrings to a plain
# customer-facing description; any unknown label is degraded generically below.
_MISSING_TRANSLATIONS: tuple[tuple[str, str], ...] = (
    (
        "guided_test_pattern",
        "a guided on-screen test-pattern photo of the display (so the dead pixels can "
        "be counted against the coverage threshold)",
    ),
    (
        "DIAGNOSTIC_CAPTURE",
        "a guided on-screen test-pattern photo of the display (so the dead pixels can "
        "be counted against the coverage threshold)",
    ),
    ("visual evidence", "a clear photo of the damage on your VoltEdge device"),
    ("device photo", "a clear photo of the damage on your VoltEdge device"),
    ("cable_bench_result", "a bench diagnostic of the charging cable"),
    ("Normal-Use", "a short note on how the damage happened (e.g. a defect vs. an accidental drop)"),
    ("cause attestation", "a short note on how the damage happened (e.g. a defect vs. an accidental drop)"),
    ("policy clause", "a little more detail about the problem so we can match it to your coverage"),
    ("component", "a short description of which part is affected and what is going wrong"),
    ("symptom", "a short description of which part is affected and what is going wrong"),
    ("classified_issue", "a short description of which part is affected and what is going wrong"),
)


def _humanize_missing(missing: list[str]) -> str:
    """Translate the engine's internal slot labels into a plain customer-facing
    description so the raw jargon NEVER reaches the model (FIX #1).

    Each label is matched against the KNOWN substrings above (first match wins). An
    unrecognized label is degraded by stripping the parenthetical "(...)" and
    replacing underscores with spaces. An empty list returns a generic phrase.
    """
    if not missing:
        return "a bit more detail to continue"

    descriptions: list[str] = []
    seen: set[str] = set()
    for label in missing:
        plain: str | None = None
        for needle, replacement in _MISSING_TRANSLATIONS:
            if needle.lower() in label.lower():
                plain = replacement
                break
        if plain is None:
            # Unknown label: strip the "(...)" qualifier and de-snake the slot name
            # so no raw jargon leaks (e.g. "some_unknown_slot (STAGE)" → "some unknown slot").
            # An unknown label can carry USER-CONTROLLED text (e.g. an image's
            # expected_subject in "image '<subject>' blocked: ..."), so scrub the result
            # before it can reach the LLM prompt (Codex round-2 MAJOR; defense-in-depth).
            base = label.split("(", 1)[0]
            plain = scrub_user_input(base.replace("_", " ").strip())
        if plain and plain not in seen:
            seen.add(plain)
            descriptions.append(plain)

    return "; ".join(descriptions) if descriptions else "a bit more detail to continue"


# Ordered jargon strippers applied to an engine rationale before it reaches the
# model. Order matters: remove whole ``key=value`` fragments first (so
# "image_type='diagnostic_capture'" goes as a unit), then dotted field paths, then
# bare snake_case identifiers, then citation refs / rule-gate codes, then any empty
# parentheses / dangling separators the removals leave behind.
_RATIONALE_JARGON_SUBS: tuple[tuple[str, str], ...] = (
    # key='value' / key=value technical fragments (image_type='diagnostic_capture',
    # snapshot.void=True, dead_pixel_count=7) — grabbed as a unit first; the LHS may
    # be dotted so it must win over the dotted-path rule below.
    (r"[\w.]+=(?:'[^']*'|\"[^\"]*\"|[\w.+\-]+)", " "),
    # section references (§5.3, §6.1, §5.5a) — BEFORE the dotted/number rules so the
    # numeric tail is consumed together with the § (else the dotted rule eats "5.2"
    # and strands a bare "§").
    (r"§\s*\d+(?:\.\d+)*[a-z]?", " "),
    # any remaining bare § glyph (a section ref with no number still reads as jargon).
    (r"§+", " "),
    # rule / gate codes — "GATE", "GATE 7a", "GATE7a", R4, R8a, G5 (the digit/space
    # part is OPTIONAL so a bare "GATE" token is stripped too).
    (r"\bGATE(?:\s*\d+[a-z]?)?\b", " "),
    (r"\b[RG]\d+[a-z]?\b", " "),
    # dotted attribute paths (damage_categories.structural_crack.present,
    # comp.charging_cable_connector) — the first segment MUST start with a letter or
    # underscore so bare decimals (5.2, 0.95) are not eaten.
    (r"\b[A-Za-z_]\w*(?:\.\w+)+\b", " "),
    # bare snake_case identifiers (cable_bench_result, void_serial, general_end)
    (r"\b\w+_\w+\b", " "),
    # arrow / bullet glyphs left mid-sentence by the removals
    (r"[→•]+", " "),
    # parentheses / brackets left holding only punctuation + whitespace
    (r"\(\s*[\\/,;:.\s]*\)", " "),
    (r"\[\s*[\\/,;:.\s]*\]", " "),
)


def _sanitize_rationale(text: str) -> str:
    """Strip internal jargon from an engine rationale before it reaches the model.

    The engine's ``rationale`` is operator-facing and dense with the exact token
    class that seeded the device confabulation — section refs (``§5.3``), rule/gate
    codes (``R4`` / ``G5``), ``key=value`` fragments (``image_type='diagnostic_capture'``),
    dotted field paths, and snake_case identifiers (``cable_bench_result``). Even with
    a "do not quote" instruction those tokens steer phrasing, so we REMOVE them rather
    than trust the model to ignore them (mirrors ``_humanize_missing``). The result is
    the plain-language remainder; if nothing customer-safe survives (the rationale was
    all jargon), a generic phrase is returned so the terminal builder never emits an
    empty rationale.
    """
    if not text:
        return "the details of your claim"
    cleaned = text
    for pattern, repl in _RATIONALE_JARGON_SUBS:
        cleaned = re.sub(pattern, repl, cleaned)
    # Collapse whitespace, drop spaces before punctuation, collapse repeated
    # separators, and trim dangling separators the removals left at the edges.
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([,;:.])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:/])(?:\s*\1)+", r"\1", cleaned)
    cleaned = cleaned.strip(" \t\r\n-–—/,;:.")
    # If the strip left nothing meaningful, degrade to a customer-safe generic.
    if len(cleaned) < 3:
        return "the details of your claim"
    return cleaned


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _slot_get(slot, name: str) -> str | None:
    """Return a non-empty stripped string attribute from a SlotRecord, else None."""
    if slot is None:
        return None
    value = getattr(slot, name, None)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _known_facts_summary(state: ClaimState) -> str:
    """Summarize the facts the customer has ALREADY provided, in plain language.

    Root cause #2 fix: the NMI prompt previously carried only the affected-component
    label + the last 6 transcript turns, so a fact that scrolled out of that window
    (the symptom, the order id) got re-asked — the "lost memory" effect from the
    screenshot. We surface the collected facts here so the builder can tell the model
    NOT to re-ask them.

    Pulls symptom / claimed_cause from classified_issue (falling back to the
    slot_record) and identity (order id / serial / email) from the slot_record.
    EVERY value here is user-derived (slot extraction over free text), so ALL of
    them — identity identifiers included — are run through ``scrub_user_input``
    before they can reach the model: a customer must not be able to smuggle
    prompt-control text via an "order number" / "serial" / "email" field
    (defense-in-depth; Codex review MAJOR). Returns "" when nothing is known yet, so
    the builder simply omits the section.
    """
    issue = state.get("classified_issue") or {}
    if not isinstance(issue, dict):
        issue = {}
    slot = state.get("slot_record")

    def _issue_or_slot(field: str) -> str | None:
        value = issue.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
        return _slot_get(slot, field)

    symptom = _issue_or_slot("symptom")
    claimed_cause = _issue_or_slot("claimed_cause")
    order_id = _slot_get(slot, "order_id")
    serial = _slot_get(slot, "serial")
    email = _slot_get(slot, "email")

    facts: list[str] = []
    if symptom:
        facts.append(f"reported problem: {scrub_user_input(symptom)}")
    if claimed_cause:
        facts.append(f"how it happened: {scrub_user_input(claimed_cause)}")
    if order_id:
        facts.append(f"order/reference number: {scrub_user_input(order_id)}")
    elif serial:
        facts.append(f"device serial: {scrub_user_input(serial)}")
    if email:
        facts.append(f"contact email: {scrub_user_input(email)}")
    return "; ".join(facts)


def _build_needs_more_info_messages(state: ClaimState) -> list[dict]:
    """Build the prompt messages asking the LLM for one short clarifying question.

    FIX #1: the prompt now injects the product grounding, the affected component's
    human label, and a HUMANIZED description of what is missing — the raw internal
    slot label (e.g. "guided_test_pattern (DIAGNOSTIC_CAPTURE)") is translated to
    plain text by ``_humanize_missing`` so the jargon that seeded the device
    confabulation never reaches the model. The engine's ``rationale`` is deliberately
    NOT passed here: it is dense operator jargon (the same token class that seeded the
    "TV" confabulation), and ``missing_text`` already states the ask and its reason in
    plain language, so adding the rationale only reopens the leak it can never improve.
    """
    decision = state["decision"]
    missing = decision.missing_or_blocking  # type: ignore[index]

    # Plain-language ask — the RAW slot label never reaches the model (FIX #1).
    missing_text = _humanize_missing(missing)
    component_label = _component_label(decision)  # type: ignore[arg-type]
    # Already-collected facts so the model never re-asks them (root cause #2).
    known_facts = _known_facts_summary(state)

    transcript_lines: list[str] = []
    for turn in (state.get("transcript") or []):
        role = turn["role"].capitalize()
        # GUARDRAIL: scrub user-supplied turns before embedding them in the prompt.
        # Raw text stays in the event log for audit; only the model sees scrubbed.
        content = turn["content"]
        if turn.get("role") == "user":
            content = scrub_user_input(content)
        transcript_lines.append(f"{role}: {content}")
    transcript_excerpt = "\n".join(transcript_lines[-6:]) if transcript_lines else "(no prior conversation)"

    system = (
        "You are a friendly warranty-claims assistant. "
        + _PRODUCT_GROUNDING
        + " Your job is to ask the customer ONE short, friendly clarifying question "
        "to gather the missing information needed to process their claim. "
        "Do not state or guess the verdict, and do not change it. Do not use jargon, "
        "internal field names, or stage codes. Refer to the product ONLY as "
        "\"your VoltEdge device\" or by the affected component named below. "
        "Never ask the customer to repeat information they have already provided. "
        "Keep it under two sentences."
    )
    already_line = (
        f"Already provided (do NOT ask for these again): {known_facts}\n"
        if known_facts
        else ""
    )
    user = (
        f"Affected component: {component_label}\n"
        f"{already_line}"
        f"Recent conversation:\n{transcript_excerpt}\n\n"
        f"What we still need from the customer: {missing_text}\n\n"
        "Ask the customer one short, friendly question to collect what we still need. "
        "Do not re-ask for anything listed as already provided."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _build_terminal_verdict_messages(state: ClaimState) -> list[dict]:
    """Build the prompt messages asking the LLM to phrase the already-decided outcome.

    FIX #1: the prompt now injects the product grounding + the affected component's
    human label so the outcome phrasing can never confabulate a device type (the
    "TV" failure mode) while phrasing an ESCALATED/APPROVED/DENIED verdict. The
    rationale is run through ``_sanitize_rationale`` and the citations show ONLY the
    verbatim policy quote — the internal clause_id / applied_as tokens are jargon and
    are dropped — so no operator-facing token reaches the model.
    """
    decision = state["decision"]  # type: ignore[index]
    verdict_label = decision.decision.value.upper()
    component_label = _component_label(decision)

    citations = ""
    if decision.policy_basis:
        # Show ONLY the verbatim policy quote (customer-safe policy language); the
        # internal clause_id / applied_as tokens are jargon and are dropped (FIX #1).
        parts = [f'"{e.quoted_text}"' for e in decision.policy_basis]
        citations = "\n".join(parts)
    else:
        citations = "(no specific citations)"

    system = (
        "You are a friendly warranty-claims assistant. "
        + _PRODUCT_GROUNDING
        + " The claims engine has already decided the outcome — you must NOT change or "
        "question it. Your only job is to phrase the outcome in plain, empathetic "
        "language in 1-2 sentences. Do not add new information or caveats beyond what "
        "is provided, and do not use internal jargon or field names. Refer to the "
        "product ONLY as \"your VoltEdge device\" or by the affected component below."
    )
    user = (
        f"Affected component: {component_label}\n"
        f"The binding verdict is: {verdict_label}\n"
        f"Rationale: {_sanitize_rationale(decision.rationale)}\n"
        f"Policy citations:\n{citations}\n\n"
        f"Write a short, plain-language summary of this outcome for the customer. "
        f"Do not change the verdict."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compose_agent_message(state: ClaimState) -> str:
    """Compose a natural-language agent message from the current claim state.

    Returns "" if state has no decision (nothing to say yet).
    Fail-closed on any LLM exception — never raises.
    """
    decision = state.get("decision")
    if decision is None:
        return ""

    verdict = decision.decision

    if verdict == DecisionVerdict.NEEDS_MORE_INFO:
        # Advisory: ask LLM for one clarifying question; NO verdict-label prefix.
        try:
            messages = _build_needs_more_info_messages(state)
            return llm.chat(messages, smart=False)
        except Exception:
            # Fail-closed: deterministic GROUNDED template. The fallback must HUMANIZE
            # missing_or_blocking exactly like the success path (_build_needs_more_info_
            # messages) — joining the raw labels here leaked internal tokens (e.g.
            # "guided_test_pattern (DIAGNOSTIC_CAPTURE)") straight to the customer (Codex R1).
            missing = decision.missing_or_blocking or []
            if missing:
                return "To continue, I just need " + _humanize_missing(missing) + "."
            return "To continue processing your claim, could you please provide a little more detail?"

    # Terminal verdicts: APPROVED / DENIED / ESCALATED
    verdict_label = verdict.value.upper()
    try:
        messages = _build_terminal_verdict_messages(state)
        phrasing = llm.chat(messages, smart=False)
        return f"{verdict_label} — {phrasing}"
    except Exception:
        # Fail-closed: deterministic one-liner. SANITIZE the rationale like the success
        # path (_build_terminal_verdict_messages) — the raw engine rationale is dense
        # operator jargon (§refs, GATE/R codes, snake_case) that must not reach the
        # customer on the degraded path either (Codex R1).
        return f"{verdict_label} — {_sanitize_rationale(decision.rationale)}"


def append_agent_turn(state: ClaimState) -> None:
    """Compose the agent message and append it as an assistant turn to the transcript.

    Creates state["transcript"] if the key is absent.
    Appends nothing if compose_agent_message returns "".
    """
    msg = compose_agent_message(state)
    if not msg:
        return

    if "transcript" not in state or state["transcript"] is None:
        state["transcript"] = []

    turn: Message = {"role": "assistant", "content": msg}
    state["transcript"].append(turn)
