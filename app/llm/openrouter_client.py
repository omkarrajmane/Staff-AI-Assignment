"""OpenRouter chat + vision client (ARCHITECTURE.md §2.3 model tiering).

Uses the OpenAI SDK pointed at OpenRouter's OpenAI-compatible endpoint. Vision
is the same chat API with image_url content parts. Difficulty routing (§2.3) is
just a model-string swap between MODEL_CHEAP (routine) and MODEL_SMART (hard).
"""

import base64
import json
import re
from functools import lru_cache

from openai import OpenAI

from app.config import get_settings


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    s = get_settings()
    # timeout=s.llm_timeout_seconds (#9): a hung provider then surfaces as an SDK
    # Timeout exception caught by the worker's _adjudicate_with_retry / the
    # validator's broad except (fail-closed), never an indefinite hang.
    return OpenAI(
        api_key=s.openrouter_api_key,
        base_url=s.openrouter_base_url,
        timeout=s.llm_timeout_seconds,
    )


def chat(messages: list[dict], *, smart: bool = False, **kwargs) -> str:
    """Single-shot chat completion. `smart=True` routes to MODEL_SMART.

    Returns the assistant message text. Extra kwargs (temperature,
    response_format, etc.) are forwarded to the SDK call.
    """
    s = get_settings()
    model = s.model_smart if smart else s.model_cheap
    kwargs.setdefault("max_tokens", s.model_max_tokens)
    # temperature=0 by default (#9) so the advisory extraction feeding the
    # deterministic engine is reproducible; an explicit kwarg still wins.
    kwargs.setdefault("temperature", s.llm_temperature)
    resp = _client().chat.completions.create(model=model, messages=messages, **kwargs)
    return resp.choices[0].message.content


def vision(messages: list[dict], **kwargs) -> str:
    """Multimodal completion against MODEL_VISION.

    Same return contract as chat(): the assistant message text.
    """
    s = get_settings()
    kwargs.setdefault("max_tokens", s.model_max_tokens)
    # temperature=0 by default (#9) — same reproducibility rationale as chat().
    kwargs.setdefault("temperature", s.llm_temperature)
    resp = _client().chat.completions.create(
        model=s.model_vision, messages=messages, **kwargs
    )
    return resp.choices[0].message.content


def build_vision_messages(
    prompt: str,
    image_bytes: bytes,
    *,
    mime: str = "image/jpeg",
    system: str | None = None,
) -> list[dict]:
    """Build OpenAI-style multimodal messages: a text part + an image_url part.

    The image_url part's url is a base64 data URI (data:{mime};base64,<...>)
    built from image_bytes. Per §2.4, only the sanitized derivative is ever
    sent — at P0 image_bytes IS that derivative.
    """
    b64 = base64.b64encode(image_bytes).decode()
    data_uri = f"data:{mime};base64,{b64}"

    user_message = {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ],
    }

    messages: list[dict] = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append(user_message)
    return messages


class StructuredOutputError(Exception):
    """Raised when complete_with_repair exhausts all repair attempts (§6.3 fail-closed)."""


def parse_json_response(text: str) -> dict:
    """Tolerant JSON parse: strip ```json fences / surrounding prose, json.loads.

    Raises ValueError on failure.
    """
    if not text or not text.strip():
        raise ValueError("Empty response — cannot parse JSON")

    # Strip ```json ... ``` or ``` ... ``` fences
    fence_pattern = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
    match = fence_pattern.search(text)
    if match:
        candidate = match.group(1).strip()
    else:
        candidate = text.strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse JSON: {exc}") from exc


def complete_with_repair(
    messages: list[dict],
    validate,
    *,
    vision: bool = False,
    smart: bool = False,
    max_repairs: int = 2,
    **kwargs,
) -> object:
    """Structured-output enforcement + bounded repair loop (§6.3).

    Loop up to (1 + max_repairs) attempts:
      - Call vision() if vision else chat() with current messages.
      - Pass the raw text to validate(text) which returns a parsed/validated
        object OR raises ValueError(msg).
      - On ValueError, append a repair message quoting the precise validation
        error and retry.
      - On exhaustion raise StructuredOutputError (caller fails closed).
    Returns validate()'s object on success.
    """
    import app.llm.openrouter_client as _self  # avoid shadowing local `vision` param

    working_messages = list(messages)

    for attempt in range(1 + max_repairs):
        if vision:
            raw = _self.vision(working_messages, **kwargs)
        else:
            raw = _self.chat(working_messages, smart=smart, **kwargs)

        try:
            return validate(raw)
        except ValueError as exc:
            if attempt == max_repairs:
                # exhausted all repair attempts — fail closed
                raise StructuredOutputError(
                    f"Structured output validation failed after {1 + max_repairs} attempts. "
                    f"Last error: {exc}"
                ) from exc

            # append model response + repair instruction quoting the precise error
            error_msg = str(exc)
            working_messages.append({"role": "assistant", "content": raw})
            working_messages.append({
                "role": "user",
                "content": (
                    f"Your previous response was invalid. "
                    f"Validation error: {error_msg}\n"
                    f"Please fix the error and respond with valid JSON only."
                ),
            })

    # unreachable — loop always returns or raises
    raise StructuredOutputError("Repair loop exited without result")
