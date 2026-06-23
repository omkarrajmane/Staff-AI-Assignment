"""Intake slot-filling seam (ARCHITECTURE.md §2.2 / design spec Component 1).

classify_issue(transcript) -> Issue
    Extracts the structured Issue from free-text conversation using the CHEAP
    LLM tier (smart=False). Fails closed: on ANY exception the caller receives
    an unknown/empty Issue and stays in NEEDS_MORE_INFO.

has_user_text(transcript) -> bool
    Returns True if any message in the transcript has role "user" and non-empty,
    non-whitespace content. Used by the orchestrator to gate classify_issue.
"""

import logging
from typing import Optional

import app.llm.openrouter_client as llm
from app.llm.openrouter_client import StructuredOutputError, parse_json_response
from app.schemas.enums import ComponentEnum
from app.schemas.state import Issue, Message

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a warranty-claim intake assistant. "
    "Extract structured information from the conversation transcript below. "
    "Respond with a JSON object containing ONLY these fields:\n"
    '  "component": one of the exact strings '
    '["main_logic_board", "led_display_touchscreen", "charging_cable_connector", '
    '"external_housing", "battery", "internal_board", "port_connector", "accessory", "unknown"]. '
    'Use "unknown" when the component is not clearly identifiable — NEVER guess.\n'
    '  "symptom": short string describing the problem (empty string if unclear).\n'
    '  "claimed_cause": optional string — omit if not mentioned.\n'
    '  "install_env": optional string — omit if not mentioned.\n'
    "Respond with valid JSON only. No prose, no markdown fences."
)

_VALID_COMPONENT_VALUES: frozenset[str] = frozenset(e.value for e in ComponentEnum)


# ---------------------------------------------------------------------------
# Validate callback — called by complete_with_repair
# ---------------------------------------------------------------------------

def _validate(text: str) -> Issue:
    """Parse LLM text into an Issue dict.

    Coerces invalid/missing component to ComponentEnum.UNKNOWN.
    Omits claimed_cause and install_env when absent or empty.
    Raises ValueError on JSON parse failure or non-object payload (triggers
    the repair loop; on exhaustion the caller catches StructuredOutputError).
    """
    parsed = parse_json_response(text)
    if not isinstance(parsed, dict):
        raise ValueError(
            f"expected a JSON object, got {type(parsed).__name__}"
        )
    data = parsed

    # Enforce field types for optional string fields.  Present-but-None is
    # treated as absent (allowed).  Present-and-wrong-type rejects the WHOLE
    # object via ValueError so the repair loop can request a corrected response;
    # on exhaustion StructuredOutputError is raised and classify_issue returns
    # an unknown/empty Issue (fail-closed: a malformed sibling field must not
    # let a valid component leak through to satisfy the INTAKE gate).
    for _field in ("symptom", "claimed_cause", "install_env"):
        _val = data.get(_field)
        if _val is not None and not isinstance(_val, str):
            raise ValueError(
                f"field '{_field}' must be a string, got {type(_val).__name__}"
            )

    raw_component = data.get("component", "")
    if isinstance(raw_component, str) and raw_component in _VALID_COMPONENT_VALUES:
        component = ComponentEnum(raw_component)
    else:
        component = ComponentEnum.UNKNOWN

    # Strip string slots: whitespace-only is treated as empty (fail-closed §0.7).
    raw_symptom = data.get("symptom")
    symptom: str = raw_symptom.strip() if isinstance(raw_symptom, str) else ""

    issue: Issue = {
        "component": component,
        "symptom": symptom,
    }

    # Optional fields: omit when absent, None, empty, or whitespace-only.
    raw_claimed_cause = data.get("claimed_cause")
    if isinstance(raw_claimed_cause, str):
        stripped_cc = raw_claimed_cause.strip()
        if stripped_cc:
            issue["claimed_cause"] = stripped_cc

    raw_install_env = data.get("install_env")
    if isinstance(raw_install_env, str):
        stripped_ie = raw_install_env.strip()
        if stripped_ie:
            issue["install_env"] = stripped_ie

    return issue


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_issue(transcript: list[Message]) -> Issue:
    """Extract/maintain the structured Issue from free-text conversation.

    Uses the CHEAP tier (smart=False, max_repairs=2).
    FAIL-CLOSED: on StructuredOutputError returns {"component": UNKNOWN, "symptom": ""}
    so the orchestrator stays at NEEDS_MORE_INFO and asks for clarification.
    This seam is ADVISORY ONLY — it never sets a verdict.
    """
    # Format the transcript into a single user message for the LLM
    transcript_text = "\n".join(
        f"{msg['role'].upper()}: {msg['content']}" for msg in transcript
    )
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f"Transcript:\n{transcript_text}"},
    ]

    try:
        result: Issue = llm.complete_with_repair(
            messages, _validate, smart=False, max_repairs=1,
            response_format={"type": "json_object"},
        )
        return result
    except Exception:
        # Fail-closed: covers StructuredOutputError, network/provider errors,
        # and any other unexpected exception.  KeyboardInterrupt and SystemExit
        # (BaseException subclasses that are NOT Exception) still propagate.
        logger.warning("classify_issue failed; returning unknown/empty Issue", exc_info=True)
        return {"component": ComponentEnum.UNKNOWN, "symptom": ""}


def has_user_text(transcript: list[Message]) -> bool:
    """Return True if any message has role 'user' and non-empty, non-whitespace content."""
    return any(
        msg.get("role") == "user" and bool(msg.get("content", "").strip())
        for msg in transcript
    )


# ---------------------------------------------------------------------------
# Pure slot-fill helpers (spec Component 2 — merge semantics; ADVISORY only)
# ---------------------------------------------------------------------------

def _is_confident_component(value) -> bool:
    """True iff `value` is a valid ComponentEnum that is NOT UNKNOWN."""
    return isinstance(value, ComponentEnum) and value != ComponentEnum.UNKNOWN


def is_issue_complete(issue: Optional[Issue]) -> bool:
    """Return True iff the issue is filled enough to clear the INTAKE gate.

    Mirrors the orchestrator INTAKE gate (orchestrator.py ~155): the issue must
    be truthy AND have a confident component (valid ComponentEnum, not UNKNOWN)
    AND a non-empty symptom string. Used to gate advisory slot-filling so an
    already-complete issue never triggers a classify_issue network call.
    """
    if not issue:
        return False
    component = issue.get("component", ComponentEnum.UNKNOWN)
    symptom = issue.get("symptom", "")
    return _is_confident_component(component) and isinstance(symptom, str) and bool(symptom.strip())


def merge_issue(existing: Optional[Issue], extracted: Optional[Issue]) -> Issue:
    """Merge `extracted` onto `existing`, preserving good values (spec Component 2).

    A field from `extracted` overwrites `existing` ONLY when it is confident:
      - `component`: a valid ComponentEnum that is not UNKNOWN.
      - string fields (`symptom`, `claimed_cause`, `install_env`): a non-empty value.
    A vague/unknown/empty extracted field NEVER clobbers an existing good value.
    This gives correction across turns while maintaining state. `existing` may be None.
    """
    merged: Issue = dict(existing) if existing else {}
    extracted = extracted or {}

    extracted_component = extracted.get("component")
    if _is_confident_component(extracted_component):
        merged["component"] = extracted_component

    for field_name in ("symptom", "claimed_cause", "install_env"):
        value = extracted.get(field_name)
        if isinstance(value, str) and value.strip():
            merged[field_name] = value.strip()

    return merged
