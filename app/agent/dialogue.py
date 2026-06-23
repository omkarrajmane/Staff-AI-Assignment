"""Deterministic slot-filling dialogue agent (v2 re-engineering, Stage 3).

PURITY CONTRACT
---------------
This module is PURE LOGIC. It calls the cheap LLM tier for slot EXTRACTION
only; it does NO file IO, writes NO events, and imports nothing from
``app.persistence`` / ``app.main``. It RETURNS results — a later stage persists
them.

WHY THIS EXISTS
---------------
The old loop re-asked already-answered questions, asked for data the backend
ignored, and never converged because it had no dialogue-state model. Here the
LLM's ONLY job is to extract slots from free text. Everything that decides what
to ask next — completeness, priority ordering, conditional requiredness, phase
selection, and stall/escalation — is PURE deterministic code keyed off
``SLOT_TABLE``. Canonical questions come verbatim from the slot table, so the
agent NEVER re-asks a slot it already has and ALWAYS terminates (it reaches
AWAITING_IMAGE when the text slots are complete, READY once a valid photo is on
file, or ESCALATED_TO_HUMAN after STALL_LIMIT non-progress answer attempts OR a
no-photo termination).

MANDATORY PHOTO — a damage photo is required for EVERY claim (policy §4 requires
visual evidence). Once the text/identity slots are complete the dialogue ALWAYS
requests a photo before it can reach READY; READY is reachable ONLY after a valid
photo is on file (``photo_count >= 1``). A customer who declines or cannot provide
a photo is ESCALATED to a human (the decline must NOT skip to READY or auto-
adjudicate); repeated non-progress *answer attempts* while awaiting the image also
escalate at STALL_LIMIT, so every answer-attempt path through AWAITING_IMAGE
terminates. (A user who only asks questions — turns ending in '?' — is intentionally
kept engaged with the photo request rather than escalated, so the await state is a
bounded re-ask loop for answer attempts, not an unconditional hard cap.)

COMPLETENESS RULE — implemented per app/schemas/dialogue.py docstring:
- Base required: ``component``, ``symptom`` (always).
- Identity group: satisfied iff ``order_id`` OR (``serial`` AND ``email``). When
  unsatisfied we surface ONE identity slot at a time (the highest-priority
  unfilled one), never all three at once.
- ``claimed_cause`` required iff the claim reads as liquid/lightning/surge.
- ``install_env`` required iff the claim reads as lightning/surge.
- ``purchase_date`` and ``plan_id`` are never required.
- A damage photo is required for every complete claim (see MANDATORY PHOTO above);
  "photo" is not a ``SLOT_TABLE`` slot — the photo gate lives in ``decide_phase``.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import app.llm.openrouter_client as llm
from app.agent.intake import classify_issue, has_user_text
from app.llm.openrouter_client import parse_json_response
from app.safety.injection import scrub_user_input
from app.schemas.dialogue import (
    SLOT_TABLE,
    DialoguePhase,
    SlotRecord,
    SlotSpec,
)
from app.schemas.enums import ComponentEnum
from app.schemas.state import Message

logger = logging.getLogger(__name__)

# Escalate after this many consecutive non-progress answer attempts on one slot.
STALL_LIMIT = 3


# ---------------------------------------------------------------------------
# Identity-slot extraction prompt (issue slots are handled by intake.classify_issue)
# ---------------------------------------------------------------------------

_IDENTITY_SYSTEM_PROMPT = (
    "You are a warranty-claim intake assistant. "
    "Extract the customer's IDENTITY details from the conversation transcript "
    "below. Respond with a JSON object containing ONLY these fields:\n"
    '  "order_id": the order number from the receipt/order confirmation — omit if not mentioned.\n'
    '  "serial": the device serial number — omit if not mentioned.\n'
    '  "email": the email address associated with the purchase — omit if not mentioned.\n'
    '  "purchase_date": roughly when the device was purchased — omit if not mentioned.\n'
    '  "plan_id": extended protection plan number — omit if not mentioned.\n'
    "Only include a field when the customer actually stated it. Do not guess. "
    "Respond with valid JSON only. No prose, no markdown fences."
)

# Liquid / lightning keyword sets (case-insensitive substring match over
# claimed_cause + symptom). Lightning is a SUBSET signal of liquid-or-lightning.
_LIQUID_KEYWORDS: tuple[str, ...] = (
    "liquid",
    "spill",
    "spilled",
    "water",
    "pool",
    "submerge",
    "submerged",
    "wet",
    "moisture",
    "flood",
)
_LIGHTNING_KEYWORDS: tuple[str, ...] = (
    "lightning",
    "surge",
    "storm",
    "power surge",
    "electrical surge",
    "voltage spike",
)

# Symptom keywords that indicate physical/cosmetic damage. Heuristic — see
# is_damage_claim(). This NO LONGER gates whether a photo is requested (a photo is
# mandatory for every claim now); it survives only as advisory classification.
_DAMAGE_SYMPTOM_KEYWORDS: tuple[str, ...] = (
    "crack",
    "cracked",
    "shatter",
    "shattered",
    "broken",
    "break",
    "dent",
    "dented",
    "scratch",
    "scratched",
    "chip",
    "chipped",
    "bent",
    "smash",
    "smashed",
    "damage",
    "damaged",
    "burn",
    "burnt",
    "burned",
    "melt",
    "melted",
    "scorch",
    "scorched",
    "water",
    "liquid",
    "spill",
    "corro",  # corrosion / corroded
    "leak",
)

# Components that are physical objects a photo could meaningfully show damage on.
# UNKNOWN and the (non-physical) ACCESSORY value are conservatively excluded.
_PHYSICAL_COMPONENTS: frozenset[ComponentEnum] = frozenset(
    c for c in ComponentEnum if c not in (ComponentEnum.UNKNOWN,)
)

# Phrase-anchored patterns that indicate the user is declining to provide a photo.
# These are INTENTIONALLY specific — bare words like "none", "cannot", "won't",
# "skip" are excluded because they fire as false positives on unrelated text
# (e.g. "none of the buttons work").  Every entry here is a multi-word phrase
# or a phrase that unambiguously references an image/photo.
_PHOTO_DECLINE_KEYWORDS: tuple[str, ...] = (
    "no photo",
    "no photos",
    "no pic",
    "no image",
    "no images",
    "don't have a photo",
    "dont have a photo",
    "do not have a photo",
    "don't have one",
    "dont have one",
    "haven't got a photo",
    "havent got a photo",
    "can't provide a photo",
    "cant provide a photo",
    "cannot provide a photo",
    "can't take a photo",
    "cant take a photo",
    "cannot take a photo",
    "can't send a photo",
    "cant send a photo",
    "cannot send a photo",
    "skip the photo",
    "skip photo",
    "without a photo",
    "without photo",
)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _validate_identity(text: str) -> dict:
    """Parse LLM text into a dict of identity slots (fail-closed coercion).

    Raises ValueError (drives the repair loop) on a non-object payload or a
    present-but-wrong-type field, mirroring intake._validate. Whitespace-only
    strings are dropped (treated as absent).
    """
    parsed = parse_json_response(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")

    out: dict = {}
    for field_name in ("order_id", "serial", "email", "purchase_date", "plan_id"):
        value = parsed.get(field_name)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(
                f"field '{field_name}' must be a string, got {type(value).__name__}"
            )
        stripped = value.strip()
        if stripped:
            out[field_name] = stripped
    return out


def _extract_identity(transcript: list[Message]) -> dict:
    """Extract identity slots via the cheap LLM tier. Fail-closed → empty dict."""
    transcript_text = "\n".join(
        f"{msg['role'].upper()}: {msg['content']}" for msg in transcript
    )
    messages = [
        {"role": "system", "content": _IDENTITY_SYSTEM_PROMPT},
        {"role": "user", "content": f"Transcript:\n{transcript_text}"},
    ]
    try:
        return llm.complete_with_repair(
            messages, _validate_identity, smart=False, max_repairs=1,
            response_format={"type": "json_object"},
        )
    except Exception:
        logger.warning("_extract_identity failed; returning empty dict", exc_info=True)
        return {}


def _scrub_transcript(transcript: list[Message]) -> list[Message]:
    """Return a copy of `transcript` with each USER turn's content scrubbed.

    GUARDRAIL (defense-in-depth): only the MODEL sees the scrubbed form; the RAW
    user text is persisted verbatim in the event log for audit. Assistant turns
    are left untouched. The deterministic engine remains the sole verdict
    authority — this scrub never affects a verdict, only prompt construction.
    """
    scrubbed: list[Message] = []
    for msg in transcript:
        if msg.get("role") == "user":
            scrubbed.append(
                {"role": "user", "content": scrub_user_input(msg.get("content", ""))}
            )
        else:
            scrubbed.append(msg)
    return scrubbed


def extract_slots(transcript: list[Message]) -> SlotRecord:
    """Extract ALL slots from the conversation using the cheap LLM tier.

    Issue slots (component/symptom/claimed_cause/install_env) come from
    intake.classify_issue; identity slots (order_id/serial/email/purchase_date/
    plan_id) come from a second cheap-tier extraction here.

    FAIL-CLOSED: any exception returns an empty SlotRecord() so a malformed
    extraction never clobbers good accumulated state downstream.

    EARLY-RETURN: if the transcript has no user text (e.g. the UI's empty-body
    POST /claims create call), return an empty SlotRecord immediately without
    calling the LLM — this makes the pure-chat create cheap and network-free.
    """
    if not has_user_text(transcript):
        return SlotRecord()

    try:
        # GUARDRAIL: scrub user turns before they reach the LLM extraction prompts.
        scrubbed = _scrub_transcript(transcript)
        with ThreadPoolExecutor(max_workers=2) as pool:
            issue_future = pool.submit(classify_issue, scrubbed)
            identity_future = pool.submit(_extract_identity, scrubbed)
            issue = issue_future.result()
            identity = identity_future.result()

        component = issue.get("component", ComponentEnum.UNKNOWN)
        symptom = issue.get("symptom", "") or ""

        # Normalize a non-confident component (UNKNOWN / wrong type) to None so a
        # failed/vague classification produces an empty slot, not a UNKNOWN value
        # that would later need special-casing in merge/completeness.
        record_component = component if _is_confident_component(component) else None

        return SlotRecord(
            component=record_component,
            symptom=symptom or None,
            claimed_cause=issue.get("claimed_cause") or None,
            install_env=issue.get("install_env") or None,
            order_id=identity.get("order_id") or None,
            serial=identity.get("serial") or None,
            email=identity.get("email") or None,
            purchase_date=identity.get("purchase_date") or None,
            plan_id=identity.get("plan_id") or None,
        )
    except Exception:
        logger.warning("extract_slots failed; returning empty SlotRecord", exc_info=True)
        return SlotRecord()


# ---------------------------------------------------------------------------
# Merge (mirrors intake.merge_issue semantics)
# ---------------------------------------------------------------------------

def _is_confident_component(value) -> bool:
    """True iff value is a valid ComponentEnum that is NOT UNKNOWN."""
    return isinstance(value, ComponentEnum) and value != ComponentEnum.UNKNOWN


def merge_slots(existing: SlotRecord, extracted: SlotRecord) -> SlotRecord:
    """Confident-merge `extracted` onto `existing`, preserving good values.

    A field from `extracted` overwrites `existing` ONLY when confident:
      - component: a valid ComponentEnum that is not UNKNOWN.
      - string fields: a non-empty value after strip().
      - photo_count: the maximum of the two (uploads only accumulate).
      - photo_declined: logical OR (a decline, once given, sticks).
    A vague/None/empty extracted field NEVER clobbers an existing good value.
    """
    merged = existing.model_copy(deep=True)

    if _is_confident_component(extracted.component):
        merged.component = extracted.component

    for field_name in (
        "symptom",
        "claimed_cause",
        "install_env",
        "order_id",
        "serial",
        "email",
        "purchase_date",
        "plan_id",
    ):
        value = getattr(extracted, field_name)
        if isinstance(value, str) and value.strip():
            setattr(merged, field_name, value.strip())

    merged.photo_count = max(existing.photo_count, extracted.photo_count)
    merged.photo_declined = existing.photo_declined or extracted.photo_declined

    return merged


# ---------------------------------------------------------------------------
# Slot-value helpers
# ---------------------------------------------------------------------------

def _slot_filled(r: SlotRecord, name: str) -> bool:
    """True iff slot `name` holds a confident value on record `r`."""
    if name == "component":
        return _is_confident_component(r.component)
    value = getattr(r, name, None)
    return isinstance(value, str) and bool(value.strip())


def identity_complete(r: SlotRecord) -> bool:
    """True iff order_id is present OR (serial AND email) are both present."""
    if _slot_filled(r, "order_id"):
        return True
    return _slot_filled(r, "serial") and _slot_filled(r, "email")


# ---------------------------------------------------------------------------
# Claim-shape detection (keyword heuristics over claimed_cause + symptom)
# ---------------------------------------------------------------------------

def _cause_symptom_text(r: SlotRecord) -> str:
    """Lower-cased concatenation of claimed_cause + symptom for keyword scanning."""
    parts = [r.claimed_cause or "", r.symptom or ""]
    return " ".join(parts).lower()


def is_lightning(r: SlotRecord) -> bool:
    """True iff the claim reads as a lightning / surge / storm event."""
    text = _cause_symptom_text(r)
    return any(kw in text for kw in _LIGHTNING_KEYWORDS)


def is_liquid_or_lightning(r: SlotRecord) -> bool:
    """True iff the claim reads as liquid damage OR lightning/surge.

    Lightning is a subset signal: any lightning claim is also liquid-or-lightning.
    """
    text = _cause_symptom_text(r)
    if any(kw in text for kw in _LIQUID_KEYWORDS):
        return True
    return is_lightning(r)


def is_damage_claim(r: SlotRecord) -> bool:
    """True iff the claim reads as physical/cosmetic damage (keyword heuristic).

    Heuristic: a confident physical component PLUS a symptom (or claimed_cause)
    that mentions a damage-type keyword (crack/shatter/dent/burn/water/etc.), or a
    liquid/lightning claim (visible damage signatures).

    NOTE: this NO LONGER gates WHETHER a photo is requested — a damage photo is
    now mandatory for EVERY complete claim (policy §4; see decide_phase). This
    classification survives only as a cheap signal for choosing the expected photo
    subject / phrasing; it is advisory and never sets a verdict.
    """
    if not _is_confident_component(r.component):
        return False
    if r.component not in _PHYSICAL_COMPONENTS:
        return False
    text = _cause_symptom_text(r)
    if any(kw in text for kw in _DAMAGE_SYMPTOM_KEYWORDS):
        return True
    return is_liquid_or_lightning(r)


# ---------------------------------------------------------------------------
# Requiredness / completeness (pure, deterministic, priority-ordered)
# ---------------------------------------------------------------------------

def _spec_is_required(spec: SlotSpec, r: SlotRecord) -> bool:
    """True iff `spec` is required for record `r` under the COMPLETENESS RULE.

    Identity-group specs are handled by the caller (one-at-a-time surfacing);
    this function reports requiredness for non-identity slots only.
    """
    if spec.conditional_kind == "liquid_or_lightning":
        return is_liquid_or_lightning(r)
    if spec.conditional_kind == "lightning":
        return is_lightning(r)
    # purchase_date and any other non-required base slot.
    return spec.required


def missing_required_slots(r: SlotRecord) -> list[SlotSpec]:
    """Return required-but-unfilled slots in PRIORITY order (lowest priority first).

    Honors:
      - base required (component, symptom);
      - identity group: if identity_complete is False, include exactly ONE
        identity slot — the highest-priority unfilled one — never all three;
      - claimed_cause required iff is_liquid_or_lightning;
      - install_env required iff is_lightning;
      - purchase_date never required.
    """
    ordered = sorted(SLOT_TABLE, key=lambda s: s.priority)
    missing: list[SlotSpec] = []
    identity_surfaced = False
    id_satisfied = identity_complete(r)

    for spec in ordered:
        if spec.fallback_group == "identity":
            # The group as a whole gates completeness. Surface ONE unfilled
            # identity slot (the highest-priority one — first in this loop).
            if id_satisfied or identity_surfaced:
                continue
            if not _slot_filled(r, spec.name):
                missing.append(spec)
                identity_surfaced = True
            continue

        if not _spec_is_required(spec, r):
            continue
        if not _slot_filled(r, spec.name):
            missing.append(spec)

    return missing


def is_complete(r: SlotRecord) -> bool:
    """True iff there are no missing required slots."""
    return not missing_required_slots(r)


def next_question(r: SlotRecord) -> Optional[tuple[str, str]]:
    """Return (slot_name, canonical_question) for the highest-priority missing slot.

    Returns None when the record is complete. NEVER returns a slot already
    filled in `r` (missing_required_slots only yields unfilled slots).
    """
    missing = missing_required_slots(r)
    if not missing:
        return None
    spec = missing[0]
    return (spec.name, spec.canonical_question)


# ---------------------------------------------------------------------------
# Phase decision
# ---------------------------------------------------------------------------

def decide_phase(r: SlotRecord, *, escalated: bool) -> DialoguePhase:
    """Pick the dialogue phase deterministically.

    A damage photo is MANDATORY for EVERY claim — policy §4 requires visual
    evidence — so the photo gate fires on completeness alone, regardless of the
    symptom wording (``is_damage_claim`` no longer gates WHETHER a photo is asked).

    escalated → ESCALATED_TO_HUMAN.
    not complete → COLLECTING.
    complete AND no photo yet AND not declined → AWAITING_IMAGE.
    READY is reachable ONLY once a valid photo is on file (photo_count >= 1).

    A declined-but-photo-less complete claim is intentionally kept OUT of READY
    (it returns AWAITING_IMAGE) so it can never auto-adjudicate; the no-photo
    termination is escalated by run_dialogue_turn (which passes escalated=True).
    """
    if escalated:
        return DialoguePhase.ESCALATED_TO_HUMAN
    if not is_complete(r):
        return DialoguePhase.COLLECTING
    if r.photo_count == 0:
        return DialoguePhase.AWAITING_IMAGE
    return DialoguePhase.READY


# ---------------------------------------------------------------------------
# Turn orchestration (PURE — returns a result, persists nothing)
# ---------------------------------------------------------------------------

@dataclass
class DialogueTurnResult:
    """The outcome of one pure dialogue turn (the caller persists it)."""

    slot_record: SlotRecord
    phase: DialoguePhase
    prev_phase: DialoguePhase
    current_slot: Optional[str]
    nonprogress_count: int
    agent_message: str


_READY_MESSAGE = (
    "Thanks — I have everything I need. Let me process your claim now; "
    "this will just take a moment."
)
_PHOTO_REQUEST_MESSAGE = (
    "To finish your claim I'll need a clear photo of the damage. Could you "
    "upload one? If you don't have a photo, just let me know."
)

# Re-ask prefixes, indexed by nonprogress_count, so consecutive reprompts for the
# SAME unfilled slot never read identically (the stall guard escalates to a human
# at STALL_LIMIT). Index 0 is the gentle case (the user gave other useful info but
# not this slot); later indices acknowledge the repeated miss more directly.
_REPROMPT_PREFIXES: tuple[str, ...] = (
    "Got it, thanks — but I still need this to look up your claim: ",
    "Thanks for that. I do still need this before I can continue: ",
    "I want to make sure I don't miss anything — I still can't proceed without this: ",
)


def _last_user_message(transcript: list[Message]) -> Optional[Message]:
    """Return the last message with role 'user', or None."""
    for msg in reversed(transcript):
        if msg.get("role") == "user":
            return msg
    return None


def _indicates_photo_decline(content: str) -> bool:
    """True iff the user text reads as declining to provide a photo."""
    text = content.strip().lower()
    if not text:
        return False
    return any(kw in text for kw in _PHOTO_DECLINE_KEYWORDS)


def _is_answer_attempt(content: str) -> bool:
    """Heuristic: the user turn is an answer attempt iff it is NOT itself a question.

    A turn that ends with '?' is treated as the user asking US something (which
    should never accrue stall). Empty/whitespace turns are not answer attempts.
    """
    text = content.strip()
    if not text:
        return False
    return not text.endswith("?")


def run_dialogue_turn(
    prev_record: SlotRecord,
    prev_phase: DialoguePhase,
    prev_current_slot: Optional[str],
    prev_nonprogress: int,
    transcript: list[Message],
) -> DialogueTurnResult:
    """Run one PURE dialogue turn: extract → merge → decide phase → pick message.

    Persists nothing and writes no events — returns a DialogueTurnResult the
    caller is responsible for persisting.

    Stall semantics: nonprogress increments ONLY when there was a slot being
    elicited (prev_current_slot is not None), the merge made NO progress, AND the
    last user turn was an answer attempt (not a question). Uploads, slot-changing
    corrections, and user questions reset the counter to 0. At STALL_LIMIT the
    turn escalates to a human with a deterministic reason.
    """
    extracted = extract_slots(transcript)
    merged = merge_slots(prev_record, extracted)

    # Detect a photo decline while we were awaiting an image.
    last_user = _last_user_message(transcript)
    if prev_phase == DialoguePhase.AWAITING_IMAGE and last_user is not None:
        if _indicates_photo_decline(last_user.get("content", "")):
            merged.photo_declined = True

    last_user_content = last_user.get("content", "") if last_user is not None else ""
    answer_attempt = _is_answer_attempt(last_user_content)

    # Stall is keyed to the SPECIFIC slot we asked for last turn — NOT to global
    # churn. An LLM re-extracting a slightly different symptom each turn must not
    # mask the fact that the asked-for identity slot is still unanswered (which
    # would both freeze the reprompt phrasing and prevent escalation forever). So
    # we count non-progress only when the slot we asked for remains required-and-
    # missing after the merge AND the user's turn was an answer attempt.
    still_missing = {s.name for s in missing_required_slots(merged)}
    asked_unanswered = (
        prev_current_slot is not None
        and prev_current_slot in still_missing
        and answer_attempt
    )

    # AWAITING_IMAGE termination guarantee: "photo" is not a SLOT_TABLE slot, so
    # the slot-stall above never counts a missing photo. We therefore count a
    # non-progress turn while awaiting the image separately — an answer attempt
    # that neither uploaded a photo (photo_count still 0) nor declined. This
    # guarantees the loop ALWAYS terminates (escalates) rather than asking for
    # the photo forever.
    awaiting_nonprogress = (
        prev_phase == DialoguePhase.AWAITING_IMAGE
        and merged.photo_count == 0
        and not merged.photo_declined
        and answer_attempt
    )

    if asked_unanswered or awaiting_nonprogress:
        nonprogress_count = prev_nonprogress + 1
    else:
        nonprogress_count = 0

    # A no-photo termination ALWAYS escalates: an explicit decline escalates
    # immediately (policy §4 requires visual evidence and a decline must not skip
    # to READY / auto-adjudicate), and repeated non-progress while awaiting the
    # image escalates at the stall limit. Slot-collection stall escalates the same
    # way. This is the SOLE place escalation is decided (decide_phase keeps a
    # declined, photo-less, complete claim out of READY but does not escalate).
    photo_required_no_photo = (
        is_complete(merged)
        and merged.photo_count == 0
        and merged.photo_declined
    )
    escalated = nonprogress_count >= STALL_LIMIT or photo_required_no_photo
    phase = decide_phase(merged, escalated=escalated)

    current_slot: Optional[str]
    if phase == DialoguePhase.ESCALATED_TO_HUMAN:
        current_slot = prev_current_slot
        if photo_required_no_photo or prev_phase == DialoguePhase.AWAITING_IMAGE:
            agent_message = (
                "I'm connecting you with a human specialist who can help. "
                "(Reason: visual evidence required by policy §4 but no photo was "
                "provided; escalating to a human specialist.)"
            )
        else:
            agent_message = (
                "I'm having trouble moving your claim forward, so I'm connecting "
                "you with a human specialist who can help. "
                f"(Reason: stalled: slot '{prev_current_slot}' unanswered after "
                f"{STALL_LIMIT} attempts.)"
            )
    elif phase == DialoguePhase.COLLECTING:
        nq = next_question(merged)
        # next_question is guaranteed non-None here (phase is COLLECTING).
        current_slot, question = nq  # type: ignore[misc]
        if prev_current_slot is not None and current_slot == prev_current_slot:
            # We asked for THIS SAME slot last turn and the user's reply did not
            # fill it. Acknowledge + re-ask, varying the phrasing per attempt so
            # consecutive reprompts never read identically (the original wart).
            idx = min(nonprogress_count, len(_REPROMPT_PREFIXES) - 1)
            agent_message = _REPROMPT_PREFIXES[idx] + question
        else:
            agent_message = question
    elif phase == DialoguePhase.AWAITING_IMAGE:
        current_slot = "photo"
        agent_message = _PHOTO_REQUEST_MESSAGE
    else:  # READY
        current_slot = None
        agent_message = _READY_MESSAGE

    return DialogueTurnResult(
        slot_record=merged,
        phase=phase,
        prev_phase=prev_phase,
        current_slot=current_slot,
        nonprogress_count=nonprogress_count,
        agent_message=agent_message,
    )
