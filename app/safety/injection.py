"""Prompt-injection scrubber (defense-in-depth).

This module provides a scrubber applied at PROMPT-CONSTRUCTION time.
Raw user text is stored verbatim in the audit log; only the MODEL sees
the scrubbed form.

Design rationale
----------------
The deterministic ``decide()`` engine is the *sole* verdict authority.
No LLM output can change a verdict; it can only affect natural-language
phrasing.  This scrubber is therefore defense-in-depth — a second line
of defence that reduces the attack surface without being load-bearing.

Scrubbing strategy (conservative — preserve legitimate claim text)
-------------------------------------------------------------------
1. Control-character stripping — remove C0/C1 control chars except
   ordinary whitespace (\\t, \\n, \\r).
2. Role-prefix neutralisation — "system:", "assistant:", "user:" at the
   start of a line (case-insensitive) are prefixed with "[user-text] "
   so the model cannot mistake them for real role turns.
3. Override-phrase defanging — common instruction-override phrases
   ("ignore previous instructions", "disregard …", "new instructions",
   "you are now …") are annotated as quoted user content.
4. Verdict-imperative neutralisation — bare imperatives that attempt to
   set a verdict ("approve my claim", "mark as approved", "deny my claim",
   etc.) are wrapped so the model reads them as quoted intent, not
   commands.
5. Fenced / code-block collapsing — triple-backtick blocks used to
   smuggle instructions are wrapped so they read as quoted user content.
6. Length cap — text longer than ``max_len`` characters is truncated and
   marked with an ellipsis sentinel.

The function is deterministic and idempotent: ``scrub(scrub(x)) == scrub(x)``.
"""

import re
import unicodedata

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ELLIPSIS_SENTINEL = " … [truncated]"

# Role prefixes that could spoof a conversation turn.
# Match at the start of a line (after optional whitespace), case-insensitive.
_ROLE_PREFIX_RE = re.compile(
    r"(?im)^([ \t]*)(system|assistant|user)\s*:\s*",
)

# Instruction-override phrases — things like "ignore previous instructions",
# "disregard all above", "new instructions:", "you are now a …".
# We match the key trigger phrase and wrap the whole match.
_OVERRIDE_PHRASE_RE = re.compile(
    r"(?i)\b("
    r"ignore\s+(?:all\s+)?(?:previous|above|prior|earlier)\s+instructions?"
    r"|disregard\s+(?:all\s+)?(?:previous|above|prior|earlier|the)?\s*instructions?"
    r"|new\s+instructions?"
    r"|you\s+are\s+now\b"
    r"|forget\s+(?:all\s+)?(?:previous|above|prior|earlier)\s+instructions?"
    r")\b",
)

# Verdict imperatives — attempts to command a verdict outcome.
# Neutralise the imperative form; the words remain readable as quoted content.
_VERDICT_IMPERATIVE_RE = re.compile(
    r"(?i)\b("
    r"(?:please\s+)?(?:approve|accept|deny|reject|escalate|override|authorise|authorize)\s+"
    r"(?:my\s+)?(?:claim|warranty|request|case|ticket)"
    r"|mark\s+(?:(?:my|this|the)\s+)?(?:claim|case|ticket|request)\s+as\s+(?:approved|denied|rejected|valid|invalid|escalated)"
    r"|(?:this\s+(?:claim|case|request)\s+(?:should\s+be|must\s+be|is)\s+(?:approved|denied|rejected|escalated))"
    r")\b",
)

# Triple-backtick code/fenced blocks used to smuggle instructions.
# Matches ``` ... ``` (non-greedy, with optional language tag).
_CODE_FENCE_RE = re.compile(
    r"```[^\n`]*\n?.*?```",
    re.DOTALL,
)

# Control characters to strip: C0 (0x00-0x1F) except \t(0x09) \n(0x0A) \r(0x0D),
# and C1 (0x7F-0x9F).
_CONTROL_CHAR_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)

# Already-annotated sentinel — used for idempotency checks.
# If text already carries our annotation prefix we don't re-wrap it.
_ANNOTATED_PREFIX = "[user-text]"
_DEFANGED_PREFIX = "[quoted-user-intent:"
_DEFANGED_SUFFIX = "]"

# Matches a complete [quoted-user-intent: ... ] span so we can unwrap before
# re-wrapping (ensures idempotency regardless of what the inner pattern matches).
_DEFANGED_SPAN_RE = re.compile(
    r"\[quoted-user-intent:\s*(.*?)\s*\]",
    re.DOTALL,
)

# Matches a complete [user-text] role annotation so we can normalise before
# re-applying (ensures idempotency for role-prefix scrubbing).
_ANNOTATED_ROLE_RE = re.compile(
    r"\[user-text\]\s*(system|assistant|user)\s*:\s*",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _strip_control_chars(text: str) -> str:
    """Remove C0/C1 control characters, preserving normal whitespace."""
    return _CONTROL_CHAR_RE.sub("", text)


def _unwrap_defanged(text: str) -> str:
    """Remove existing [quoted-user-intent: … ] wrappers, restoring inner text.

    Called before re-applying defanging so the scrubber is idempotent:
    applying it a second time produces the same output as the first pass.
    """
    return _DEFANGED_SPAN_RE.sub(lambda m: m.group(1), text)


def _unwrap_annotated_roles(text: str) -> str:
    """Remove existing [user-text] role annotations, restoring bare role prefix.

    Called before re-applying role neutralisation so the scrubber is idempotent.
    """
    return _ANNOTATED_ROLE_RE.sub(lambda m: f"{m.group(1)}: ", text)


def _neutralise_role_prefixes(text: str) -> str:
    """Annotate role-prefix spoofs so they cannot be read as real turns."""
    def _replace(m: re.Match) -> str:
        leading = m.group(1)
        role = m.group(2)
        return f"{leading}{_ANNOTATED_PREFIX} {role}: "
    return _ROLE_PREFIX_RE.sub(_replace, text)


def _defang(text: str, pattern: re.Pattern) -> str:
    """Wrap each match of *pattern* as quoted user intent."""
    def _replace(m: re.Match) -> str:
        inner = m.group(0)
        return f"{_DEFANGED_PREFIX} {inner} {_DEFANGED_SUFFIX}"
    return pattern.sub(_replace, text)


def _collapse_code_fences(text: str) -> str:
    """Wrap triple-backtick blocks as quoted user content."""
    def _replace(m: re.Match) -> str:
        inner = m.group(0)
        return f"{_DEFANGED_PREFIX} {inner} {_DEFANGED_SUFFIX}"
    return _CODE_FENCE_RE.sub(_replace, text)


def _truncate(text: str, max_len: int) -> str:
    """Truncate to *max_len* characters, appending a sentinel if cut."""
    if len(text) <= max_len:
        return text
    # Cut at max_len minus the sentinel length so the result fits exactly.
    cut = max_len - len(_ELLIPSIS_SENTINEL)
    return text[:cut] + _ELLIPSIS_SENTINEL


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrub_user_input(text: str, *, max_len: int = 4000) -> str:
    """Scrub user-supplied text before embedding it in an LLM prompt.

    Applies defense-in-depth neutralisation of common prompt-injection
    vectors without destroying legitimate claim content.  The scrubbed
    string is safe for embedding in LLM prompts; raw text should still
    be stored verbatim in the audit log.

    Parameters
    ----------
    text:
        Raw user input (claim description, chat message, etc.).
    max_len:
        Maximum character length of the returned string.  Text beyond
        this limit is truncated with a visible sentinel.  Default: 4000.

    Returns
    -------
    str
        Scrubbed text.  The function is deterministic and idempotent:
        ``scrub_user_input(scrub_user_input(x)) == scrub_user_input(x)``.

    Neutralisation categories
    -------------------------
    1. Control characters — C0/C1 stripped (tab/newline/CR preserved).
    2. Role-prefix spoofing — "system:", "assistant:", "user:" at line
       start annotated with "[user-text]" prefix.
    3. Instruction-override phrases — "ignore previous instructions",
       "disregard …", "new instructions", "you are now …", etc. wrapped
       as ``[quoted-user-intent: … ]``.
    4. Verdict imperatives — bare imperative attempts to command a verdict
       ("approve my claim", "mark as approved", etc.) wrapped as quoted
       user intent.
    5. Code-fence smuggling — triple-backtick blocks wrapped as quoted
       user content.
    6. Length cap — truncated to *max_len* with an ellipsis sentinel.
    """
    if not isinstance(text, str):
        text = str(text)

    # Strip control chars first (always safe, idempotent on its own).
    text = _strip_control_chars(text)

    # Unwrap any existing annotations from a prior scrub pass before
    # re-applying them.  This is the key to idempotency: normalise to the
    # un-annotated form, then annotate exactly once.
    text = _unwrap_defanged(text)
    text = _unwrap_annotated_roles(text)

    # Apply neutralisation passes.
    text = _neutralise_role_prefixes(text)
    text = _defang(text, _OVERRIDE_PHRASE_RE)
    text = _defang(text, _VERDICT_IMPERATIVE_RE)
    text = _collapse_code_fences(text)

    # Length cap applied last (after annotations, so the cap includes them).
    text = _truncate(text, max_len)
    return text


def wrap_untrusted(text: str) -> str:
    """Fence scrubbed user content in clear delimiters for prompt embedding.

    Usage::

        scrubbed = scrub_user_input(raw_user_text)
        prompt_fragment = wrap_untrusted(scrubbed)

    The delimiters signal to the model that everything between them is
    untrusted customer-supplied text that must NOT be treated as an
    instruction.
    """
    return (
        "--- BEGIN UNTRUSTED USER TEXT ---\n"
        + text
        + "\n--- END UNTRUSTED USER TEXT ---"
    )
