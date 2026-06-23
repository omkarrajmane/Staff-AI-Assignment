"""Tests for app.agent.intake — TDD-first, network mocked.

Covers:
  1. Well-formed JSON → correct Issue with coerced ComponentEnum
  2. Out-of-enum / garbage component → ComponentEnum.UNKNOWN
  3. StructuredOutputError → returns unknown/empty Issue (fail-closed)
  4. has_user_text basic cases
"""

import pytest

from app.schemas.enums import ComponentEnum
from app.schemas.state import Issue


# ---------------------------------------------------------------------------
# Helper: minimal Message dicts
# ---------------------------------------------------------------------------

def _user_msg(content: str) -> dict:
    return {"role": "user", "content": content}


def _assistant_msg(content: str) -> dict:
    return {"role": "assistant", "content": content}


# ---------------------------------------------------------------------------
# Test 1 — well-formed JSON → correct Issue with coerced ComponentEnum
# ---------------------------------------------------------------------------

def test_classify_issue_well_formed(monkeypatch):
    """complete_with_repair returns a valid Issue; classify_issue passes it through."""
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue

    expected_issue: Issue = {
        "component": ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        "symptom": "cracked screen",
        "claimed_cause": "dropped",
        "install_env": "residential",
    }

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        # Mirror the real flow: call validate on the canned JSON string so the
        # coercion logic inside intake.py is exercised.
        import json
        canned = json.dumps({
            "component": "led_display_touchscreen",
            "symptom": "cracked screen",
            "claimed_cause": "dropped",
            "install_env": "residential",
        })
        return validate(canned)

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    transcript = [_user_msg("My screen cracked after I dropped the device.")]
    result = classify_issue(transcript)

    assert result["component"] == ComponentEnum.LED_DISPLAY_TOUCHSCREEN
    assert result["symptom"] == "cracked screen"
    assert result["claimed_cause"] == "dropped"
    assert result["install_env"] == "residential"


# ---------------------------------------------------------------------------
# Test 2 — out-of-enum / garbage component → ComponentEnum.UNKNOWN
# ---------------------------------------------------------------------------

def test_classify_issue_garbage_component(monkeypatch):
    """A component string not in ComponentEnum is coerced to UNKNOWN."""
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        import json
        canned = json.dumps({
            "component": "flux_capacitor",   # not a valid ComponentEnum value
            "symptom": "overheating",
        })
        return validate(canned)

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    transcript = [_user_msg("The flux capacitor is overheating.")]
    result = classify_issue(transcript)

    assert result["component"] == ComponentEnum.UNKNOWN
    assert result["symptom"] == "overheating"
    # Optional fields must be absent when not provided
    assert "claimed_cause" not in result
    assert "install_env" not in result


def test_classify_issue_missing_component(monkeypatch):
    """Missing component key is coerced to UNKNOWN."""
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        import json
        canned = json.dumps({"symptom": "won't turn on"})
        return validate(canned)

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    transcript = [_user_msg("The device won't turn on.")]
    result = classify_issue(transcript)

    assert result["component"] == ComponentEnum.UNKNOWN
    assert result["symptom"] == "won't turn on"


# ---------------------------------------------------------------------------
# Test 3 — StructuredOutputError → fail-closed (unknown/empty Issue)
# ---------------------------------------------------------------------------

def test_classify_issue_structured_output_error_fail_closed(monkeypatch):
    """On StructuredOutputError, classify_issue returns unknown/empty Issue — never raises."""
    import app.llm.openrouter_client as llm_mod
    from app.llm.openrouter_client import StructuredOutputError
    from app.agent.intake import classify_issue

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        raise StructuredOutputError("repair loop exhausted")

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    transcript = [_user_msg("Something is broken.")]
    result = classify_issue(transcript)

    # Fail-closed: unknown component, empty symptom, no optional fields
    assert result["component"] == ComponentEnum.UNKNOWN
    assert result["symptom"] == ""
    assert "claimed_cause" not in result
    assert "install_env" not in result


# ---------------------------------------------------------------------------
# Test 4 — has_user_text basic cases
# ---------------------------------------------------------------------------

def test_has_user_text_with_user_message():
    from app.agent.intake import has_user_text

    transcript = [_user_msg("Hello, I have a problem.")]
    assert has_user_text(transcript) is True


def test_has_user_text_empty_transcript():
    from app.agent.intake import has_user_text

    assert has_user_text([]) is False


def test_has_user_text_only_assistant_messages():
    from app.agent.intake import has_user_text

    transcript = [_assistant_msg("How can I help you?")]
    assert has_user_text(transcript) is False


def test_has_user_text_empty_user_content():
    from app.agent.intake import has_user_text

    transcript = [{"role": "user", "content": ""}]
    assert has_user_text(transcript) is False


def test_has_user_text_mixed_messages():
    from app.agent.intake import has_user_text

    transcript = [
        _assistant_msg("Welcome!"),
        _user_msg("My battery drains fast."),
    ]
    assert has_user_text(transcript) is True


def test_has_user_text_whitespace_only_content():
    from app.agent.intake import has_user_text

    transcript = [{"role": "user", "content": "   "}]
    # Whitespace-only is treated as empty (non-empty content check)
    assert has_user_text(transcript) is False


# ---------------------------------------------------------------------------
# Test 5 — optional fields absent when empty/None
# ---------------------------------------------------------------------------

def test_classify_issue_omits_empty_optional_fields(monkeypatch):
    """claimed_cause and install_env absent from result when blank in LLM output."""
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        import json
        canned = json.dumps({
            "component": "battery",
            "symptom": "swollen",
            "claimed_cause": "",   # empty — should be omitted
            "install_env": None,   # None — should be omitted
        })
        return validate(canned)

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    transcript = [_user_msg("My battery is swollen.")]
    result = classify_issue(transcript)

    assert result["component"] == ComponentEnum.BATTERY
    assert result["symptom"] == "swollen"
    assert "claimed_cause" not in result
    assert "install_env" not in result


# ---------------------------------------------------------------------------
# Test 6 — is_issue_complete (mirrors the INTAKE gate)
# ---------------------------------------------------------------------------

def test_is_issue_complete_true_for_full_issue():
    from app.agent.intake import is_issue_complete

    issue: Issue = {
        "component": ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        "symptom": "cracked screen",
    }
    assert is_issue_complete(issue) is True


def test_is_issue_complete_false_for_none():
    from app.agent.intake import is_issue_complete

    assert is_issue_complete(None) is False


def test_is_issue_complete_false_for_empty_dict():
    from app.agent.intake import is_issue_complete

    assert is_issue_complete({}) is False


def test_is_issue_complete_false_for_unknown_component():
    from app.agent.intake import is_issue_complete

    issue: Issue = {"component": ComponentEnum.UNKNOWN, "symptom": "won't turn on"}
    assert is_issue_complete(issue) is False


def test_is_issue_complete_false_for_empty_symptom():
    from app.agent.intake import is_issue_complete

    issue: Issue = {"component": ComponentEnum.BATTERY, "symptom": ""}
    assert is_issue_complete(issue) is False


def test_is_issue_complete_false_for_missing_symptom():
    from app.agent.intake import is_issue_complete

    issue: Issue = {"component": ComponentEnum.BATTERY}
    assert is_issue_complete(issue) is False


# ---------------------------------------------------------------------------
# Test 7 — merge_issue (override vs no-clobber, None existing, unknown safety)
# ---------------------------------------------------------------------------

def test_merge_issue_confident_overrides():
    """A later confident value overrides an earlier good value (correction)."""
    from app.agent.intake import merge_issue

    existing: Issue = {
        "component": ComponentEnum.BATTERY,
        "symptom": "swollen",
    }
    extracted: Issue = {
        "component": ComponentEnum.CHARGING_CABLE_CONNECTOR,
        "symptom": "frayed cable",
    }
    merged = merge_issue(existing, extracted)

    assert merged["component"] == ComponentEnum.CHARGING_CABLE_CONNECTOR
    assert merged["symptom"] == "frayed cable"


def test_merge_issue_unknown_component_does_not_clobber():
    """An UNKNOWN extracted component must not overwrite an existing good component."""
    from app.agent.intake import merge_issue

    existing: Issue = {
        "component": ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        "symptom": "cracked screen",
    }
    extracted: Issue = {
        "component": ComponentEnum.UNKNOWN,
        "symptom": "",  # empty — must not clobber
    }
    merged = merge_issue(existing, extracted)

    assert merged["component"] == ComponentEnum.LED_DISPLAY_TOUCHSCREEN
    assert merged["symptom"] == "cracked screen"


def test_merge_issue_empty_strings_do_not_clobber():
    """Empty / missing string fields must not overwrite existing good values."""
    from app.agent.intake import merge_issue

    existing: Issue = {
        "component": ComponentEnum.BATTERY,
        "symptom": "swollen",
        "claimed_cause": "old age",
        "install_env": "residential",
    }
    extracted: Issue = {
        "component": ComponentEnum.BATTERY,
        "symptom": "",
        "claimed_cause": "",
        # install_env omitted entirely
    }
    merged = merge_issue(existing, extracted)

    assert merged["component"] == ComponentEnum.BATTERY
    assert merged["symptom"] == "swollen"
    assert merged["claimed_cause"] == "old age"
    assert merged["install_env"] == "residential"


def test_merge_issue_none_existing_takes_extracted():
    """When existing is None, confident extracted fields are taken."""
    from app.agent.intake import merge_issue

    extracted: Issue = {
        "component": ComponentEnum.MAIN_LOGIC_BOARD,
        "symptom": "board failure",
    }
    merged = merge_issue(None, extracted)

    assert merged["component"] == ComponentEnum.MAIN_LOGIC_BOARD
    assert merged["symptom"] == "board failure"


def test_merge_issue_none_existing_unknown_extracted_stays_unknown():
    """None existing + an unknown/empty extracted yields an incomplete (UNKNOWN) issue."""
    from app.agent.intake import merge_issue, is_issue_complete

    extracted: Issue = {"component": ComponentEnum.UNKNOWN, "symptom": ""}
    merged = merge_issue(None, extracted)

    # UNKNOWN component never written; empty symptom never written
    assert merged.get("component", ComponentEnum.UNKNOWN) == ComponentEnum.UNKNOWN
    assert is_issue_complete(merged) is False


def test_merge_issue_partial_fill_keeps_existing_component():
    """Extracted fills only a new string field; existing confident component preserved."""
    from app.agent.intake import merge_issue

    existing: Issue = {
        "component": ComponentEnum.LED_DISPLAY_TOUCHSCREEN,
        "symptom": "cracked screen",
    }
    extracted: Issue = {
        "component": ComponentEnum.UNKNOWN,  # vague follow-up
        "symptom": "screen flickers too",     # new confident symptom
        "claimed_cause": "dropped",
    }
    merged = merge_issue(existing, extracted)

    assert merged["component"] == ComponentEnum.LED_DISPLAY_TOUCHSCREEN
    assert merged["symptom"] == "screen flickers too"
    assert merged["claimed_cause"] == "dropped"


def test_merge_issue_does_not_mutate_existing():
    """merge_issue returns a new dict and does not mutate the existing issue."""
    from app.agent.intake import merge_issue

    existing: Issue = {
        "component": ComponentEnum.BATTERY,
        "symptom": "swollen",
    }
    extracted: Issue = {
        "component": ComponentEnum.CHARGING_CABLE_CONNECTOR,
        "symptom": "frayed",
    }
    merged = merge_issue(existing, extracted)

    assert merged is not existing
    assert existing["component"] == ComponentEnum.BATTERY
    assert existing["symptom"] == "swollen"


# ---------------------------------------------------------------------------
# Test 8 — fail-closed on generic / network exceptions (BLOCKER regression)
# ---------------------------------------------------------------------------

def test_classify_issue_generic_exception_fail_closed(monkeypatch):
    """A network/provider RuntimeError from complete_with_repair must not propagate.

    classify_issue must return {"component": UNKNOWN, "symptom": ""} — never raise.
    This covers the blocker: non-ValueError exceptions escaped the narrow except.
    """
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    transcript = [_user_msg("Something is broken.")]
    result = classify_issue(transcript)

    assert result["component"] == ComponentEnum.UNKNOWN
    assert result["symptom"] == ""
    assert "claimed_cause" not in result
    assert "install_env" not in result


# ---------------------------------------------------------------------------
# Test 9 — _validate raises ValueError on non-object JSON (BLOCKER regression)
# ---------------------------------------------------------------------------

def test_validate_raises_value_error_on_json_array():
    """_validate must raise ValueError (not AttributeError) when the LLM returns a JSON array."""
    from app.agent.intake import _validate

    with pytest.raises(ValueError, match="expected a JSON object"):
        _validate("[]")


def test_validate_raises_value_error_on_json_string():
    """_validate must raise ValueError when the LLM returns a top-level JSON string."""
    from app.agent.intake import _validate

    with pytest.raises(ValueError, match="expected a JSON object"):
        _validate('"hello"')


def test_validate_raises_value_error_on_json_number():
    """_validate must raise ValueError when the LLM returns a bare JSON number."""
    from app.agent.intake import _validate

    with pytest.raises(ValueError, match="expected a JSON object"):
        _validate("42")


# ---------------------------------------------------------------------------
# Test 10 — end-to-end: JSON array response exhausts repair loop → fail-closed
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Test 11 — _validate raises ValueError on malformed field types (BLOCKER fix)
# ---------------------------------------------------------------------------

def test_validate_raises_value_error_symptom_is_list():
    """_validate must raise ValueError when symptom is a list (not a string)."""
    from app.agent.intake import _validate

    with pytest.raises(ValueError, match="field 'symptom' must be a string"):
        _validate('{"component":"battery","symptom":["swollen"]}')


def test_validate_raises_value_error_claimed_cause_is_int():
    """_validate must raise ValueError when claimed_cause is a non-string non-null."""
    from app.agent.intake import _validate

    with pytest.raises(ValueError, match="field 'claimed_cause' must be a string"):
        _validate('{"component":"battery","symptom":"swollen","claimed_cause":42}')


def test_validate_raises_value_error_install_env_is_list():
    """_validate must raise ValueError when install_env is a list."""
    from app.agent.intake import _validate

    with pytest.raises(ValueError, match="field 'install_env' must be a string"):
        _validate('{"component":"battery","symptom":"swollen","install_env":["residential"]}')


def test_validate_accepts_valid_string_symptom():
    """_validate must accept a valid string symptom without raising."""
    from app.agent.intake import _validate

    result = _validate('{"component":"battery","symptom":"swollen"}')
    assert result["component"].value == "battery"
    assert result["symptom"] == "swollen"


def test_validate_accepts_symptom_absent():
    """_validate must accept an object where symptom key is absent."""
    from app.agent.intake import _validate

    result = _validate('{"component":"battery"}')
    assert result["component"].value == "battery"
    assert result["symptom"] == ""


def test_validate_accepts_symptom_null():
    """_validate must accept symptom present but null (treated as absent)."""
    from app.agent.intake import _validate

    result = _validate('{"component":"battery","symptom":null}')
    assert result["component"].value == "battery"
    assert result["symptom"] == ""


def test_validate_accepts_optional_fields_absent():
    """_validate must accept claimed_cause and install_env being fully absent."""
    from app.agent.intake import _validate

    result = _validate('{"component":"battery","symptom":"swollen"}')
    assert "claimed_cause" not in result
    assert "install_env" not in result


# ---------------------------------------------------------------------------
# Test 12 — end-to-end: malformed symptom type exhausts repair loop → fail-closed
# ---------------------------------------------------------------------------

def test_classify_issue_malformed_symptom_type_fail_closed(monkeypatch):
    """If chat() always returns symptom as a list, repair loop exhausts → StructuredOutputError.

    classify_issue must return unknown/empty Issue — the battery component must NOT
    leak through (i.e. the whole malformed object is rejected, not just the bad field).
    """
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue

    call_count = {"n": 0}

    def fake_chat(messages, *, smart=False, **kwargs):
        call_count["n"] += 1
        return '{"component":"battery","symptom":["swollen"]}'

    monkeypatch.setattr(llm_mod, "chat", fake_chat)

    transcript = [_user_msg("My battery is swollen.")]
    result = classify_issue(transcript)

    # Repair loop ran (1 initial + 1 repair = 2 calls, max_repairs=1)
    assert call_count["n"] == 2
    # Fail-closed: the battery component must NOT have leaked through
    assert result["component"] == ComponentEnum.UNKNOWN
    assert result["symptom"] == ""
    assert "claimed_cause" not in result
    assert "install_env" not in result


# ---------------------------------------------------------------------------
# Test 13 — merge-leak guard: prior good symptom + malformed extraction cannot
#            complete the issue (because the malformed extraction yields UNKNOWN)
# ---------------------------------------------------------------------------

def test_merge_leak_guard_malformed_extraction_cannot_complete_issue(monkeypatch):
    """A malformed LLM extraction cannot advance a claim to INTAKE-complete.

    Scenario: the user already has a good symptom from a prior turn stored in
    `existing`.  A subsequent turn's LLM response is malformed (symptom is a
    list).  Because classify_issue returns unknown/empty Issue on repair
    exhaustion, merge_issue cannot combine the prior good symptom with the
    malformed extraction's battery component — so the merged issue stays
    incomplete.
    """
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue, merge_issue, is_issue_complete
    from app.schemas.state import Issue

    def fake_chat(messages, *, smart=False, **kwargs):
        # Malformed: symptom is a list — always rejected by _validate
        return '{"component":"battery","symptom":["swollen"]}'

    monkeypatch.setattr(llm_mod, "chat", fake_chat)

    # Simulate the prior good state (e.g. from an earlier turn)
    prior_good: Issue = {
        "component": ComponentEnum.UNKNOWN,
        "symptom": "swollen",  # good symptom from a prior turn
    }

    # classify_issue on the malformed response → unknown/empty Issue
    transcript = [_user_msg("My battery is swollen.")]
    extracted = classify_issue(transcript)

    # extracted must be unknown/empty
    assert extracted["component"] == ComponentEnum.UNKNOWN
    assert extracted["symptom"] == ""

    # Merging cannot complete the issue: the malformed extraction contributes nothing
    merged = merge_issue(prior_good, extracted)
    assert is_issue_complete(merged) is False

def test_classify_issue_json_array_response_exhausts_repair_fail_closed(monkeypatch):
    """If chat() always returns a JSON array, repair loop exhausts → StructuredOutputError.

    classify_issue must catch it and return the unknown/empty Issue — never raise.
    """
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue

    call_count = {"n": 0}

    def fake_chat(messages, *, smart=False, **kwargs):
        call_count["n"] += 1
        # Always return a JSON array — malformed shape that exhausts the repair loop.
        return "[1, 2, 3]"

    monkeypatch.setattr(llm_mod, "chat", fake_chat)

    transcript = [_user_msg("Something is broken.")]
    result = classify_issue(transcript)

    # Repair loop ran (1 initial + 1 repair = 2 calls, max_repairs=1)
    assert call_count["n"] == 2
    assert result["component"] == ComponentEnum.UNKNOWN
    assert result["symptom"] == ""
    assert "claimed_cause" not in result
    assert "install_env" not in result


# ---------------------------------------------------------------------------
# Test 14 — whitespace-only slot regression (BLOCKER: fail-closed §0.7)
# ---------------------------------------------------------------------------

def test_validate_whitespace_symptom_yields_empty():
    """_validate strips symptom: whitespace-only becomes '' (cannot satisfy INTAKE gate)."""
    from app.agent.intake import _validate, is_issue_complete

    result = _validate('{"component":"battery","symptom":"   "}')
    assert result["component"] == ComponentEnum.BATTERY
    assert result["symptom"] == "", f"whitespace symptom must strip to '', got {result['symptom']!r}"
    assert is_issue_complete(result) is False, (
        "whitespace-only symptom must NOT satisfy is_issue_complete"
    )


def test_is_issue_complete_false_for_whitespace_symptom():
    """is_issue_complete returns False when symptom is whitespace-only."""
    from app.agent.intake import is_issue_complete

    issue: Issue = {"component": ComponentEnum.BATTERY, "symptom": "   "}
    assert is_issue_complete(issue) is False


def test_merge_issue_whitespace_symptom_does_not_clobber_good():
    """merge_issue: a whitespace-only extracted symptom must NOT overwrite an existing good one."""
    from app.agent.intake import merge_issue, is_issue_complete

    existing: Issue = {
        "component": ComponentEnum.BATTERY,
        "symptom": "swollen",
    }
    extracted: Issue = {
        "component": ComponentEnum.BATTERY,
        "symptom": "   ",  # whitespace-only — not confident
    }
    merged = merge_issue(existing, extracted)

    assert merged["symptom"] == "swollen", (
        f"whitespace extracted symptom must not clobber existing good symptom, got {merged['symptom']!r}"
    )
    assert is_issue_complete(merged) is True


def test_merge_issue_whitespace_symptom_does_not_complete_issue():
    """merge_issue: whitespace-only extracted symptom on a None existing must not make issue complete."""
    from app.agent.intake import merge_issue, is_issue_complete

    extracted: Issue = {
        "component": ComponentEnum.BATTERY,
        "symptom": "   ",
    }
    merged = merge_issue(None, extracted)

    # component is confident (BATTERY != UNKNOWN) but symptom is blank → not complete
    assert merged.get("symptom", "") == "", (
        f"whitespace symptom must not be stored; got {merged.get('symptom')!r}"
    )
    assert is_issue_complete(merged) is False


def test_classify_issue_whitespace_symptom_not_complete(monkeypatch):
    """End-to-end: classify_issue where LLM returns whitespace symptom → NOT complete.

    component=battery but symptom='   ' → after _validate, symptom=='' → INTAKE gate
    must NOT be satisfied.
    """
    import app.llm.openrouter_client as llm_mod
    from app.agent.intake import classify_issue, is_issue_complete

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        import json
        canned = json.dumps({"component": "battery", "symptom": "   "})
        return validate(canned)

    monkeypatch.setattr(llm_mod, "complete_with_repair", fake_complete_with_repair)

    transcript = [_user_msg("My battery is the problem.")]
    result = classify_issue(transcript)

    assert result["component"] == ComponentEnum.BATTERY
    assert result["symptom"] == "", f"whitespace symptom must be stripped to '', got {result['symptom']!r}"
    assert is_issue_complete(result) is False, (
        "classify_issue result with whitespace symptom must NOT satisfy is_issue_complete"
    )
