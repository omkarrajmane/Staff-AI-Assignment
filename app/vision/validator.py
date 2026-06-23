"""Visual validator (ARCHITECTURE.md §6).

Turns an uploaded image into a structured VoltEdgeDamageReport via the vision
model. Findings are ordinal (no fake precision). Quality gating (§6.5) can
short-circuit to needs_reupload/rejected. The Reasoning Engine NEVER eyeballs raw
pixels to adjudicate — it consumes the typed report (firewall against
prompt-injection-via-image, §2.4).

P0 NOTE: provenance-before-sanitize (§6.4) and anti-fraud are architecture-only;
the prototype computes the report from the uploaded image and fills `provenance`
with conservative defaults.

Pipeline (§6.5 → §6.3 → §6.2):
  1. Quality gate (cheap Pillow checks) — hard fail short-circuits before any VLM call.
  2. VLM + repair loop — structured-output enforcement via complete_with_repair.
  3. Map to discriminated union — success → DamageReportOK, exhaustion → needs_reupload.
"""

import re
import warnings
from io import BytesIO
from typing import Callable

from PIL import Image, UnidentifiedImageError
from PIL.Image import DecompressionBombError, DecompressionBombWarning

# #4 BELT-AND-SUSPENDERS — Pillow only RAISES DecompressionBombError above ~2x
# MAX_IMAGE_PIXELS; in the band (MAX, 2*MAX] it merely emits a
# DecompressionBombWarning and proceeds to decode. Promote that warning to an
# error so a band image can never silently slip through the decoder path. The
# explicit pixel-count check in _run_quality_gate is the primary guard; this is
# defense-in-depth.
warnings.simplefilter("error", DecompressionBombWarning)

import app.llm.openrouter_client as llm
from app.llm.openrouter_client import StructuredOutputError
from app.schemas.damage_report import (
    DamageReportBody,
    DamageReportNeedsReupload,
    DamageReportOK,
    DamageReportRejected,
    VoltEdgeDamageReport,
)
from app.schemas.enums import ComponentEnum, SeverityOrdinal

# ---------------------------------------------------------------------------
# Quality gate thresholds (§6.5)
# ---------------------------------------------------------------------------

# Minimum short edge in pixels to pass resolution check
_MIN_SHORT_EDGE_PX = 200

# #4 — decompression-bomb / OOM guard. A maliciously crafted image can be tiny
# on disk yet enormous once decoded. We cap BOTH the long edge and (via Pillow's
# built-in MAX_IMAGE_PIXELS) the total pixel count, rejecting before any
# grayscale conversion / numpy allocation. Both caps are generous relative to the
# valid fixtures in data/images/* (largest is 3072x4080 ≈ 12.5MP).
_MAX_LONG_EDGE_PX = 12000
_MAX_IMAGE_PIXELS = 40_000_000  # ~40MP; well above any legitimate device photo

# Brightness: mean pixel value (0–255). Below this → "dark".
_MIN_MEAN_BRIGHTNESS = 30

# Blur metric: stddev of grayscale pixel values. Below this → "blurry".
# A uniform image has stddev ≈ 0; a blurry image has low variance.
_MIN_BLUR_STDDEV = 5.0

# Forbidden metric / fake-precision field patterns in VLM output
_FORBIDDEN_FIELD_RE = re.compile(r".*_(mm|pct|cm|px|count_exact)\b", re.IGNORECASE)
# These specific fields are always forbidden at the top level
_FORBIDDEN_FIELDS: frozenset[str] = frozenset({
    "crack_length_mm", "crack_width_mm", "area_pct", "damage_area_pct",
    "damaged_area_pct",
})

# Map image_type values → which expected_subject values they satisfy
_IMAGE_TYPE_TO_SUBJECT: dict[str, str] = {
    "device_photo": "device_photo",
    "receipt": "receipt",
    "serial_label": "serial_label",
    "diagnostic_capture": "diagnostic_capture",
}

# System prompt for the VLM
_VISION_SYSTEM_PROMPT = (
    "You are a warranty-claim visual inspector. "
    "Respond with a single JSON object matching the VoltEdgeDamageReport schema. "
    "Use ONLY ordinal severity values: none, low, med, high. "
    "Never include measurement fields (e.g. crack_length_mm, area_pct). "
    "If the component cannot be identified, set detected_component to 'unknown'. "
    "dead_pixel_count must be null unless image_type is 'diagnostic_capture'."
)

_VISION_USER_PROMPT_TEMPLATE = (
    "Inspect this image uploaded as '{expected_subject}'. "
    "Return a JSON object with these required fields: image_type, detected_component, "
    "damage_categories (structural_crack, cosmetic_only, dead_pixels, backlight_failure, "
    "liquid_indicator, corrosion, burn_fire, broken_seal_tampering, debris_infestation — "
    "each with present, confidence, evidence, severity_ordinal), dead_pixel_count, "
    "receipt_ocr, serial_ocr, quality, overall_confidence, provenance. "
    "Use only ordinal severity values: none, low, med, high. "
    "No measurement fields. No markdown fences."
)


# ---------------------------------------------------------------------------
# Quality gate (§6.5) — cheap Pillow checks, always before any VLM call
# ---------------------------------------------------------------------------

def _run_quality_gate(
    image_bytes: bytes, expected_subject: str
) -> VoltEdgeDamageReport | None:
    """Run Pillow-based quality checks.

    Returns a DamageReportRejected or DamageReportNeedsReupload if the image
    fails a hard quality check, or None if the image passes and VLM should proceed.
    """
    # #4 — bound the decoder's pixel budget for this call so a pixel-bomb raises
    # DecompressionBombError on open() instead of allocating gigabytes. Pillow's
    # MAX_IMAGE_PIXELS is a module global; we set it conservatively here (the cap
    # is generous vs. any legitimate device photo, see _MAX_IMAGE_PIXELS).
    Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS

    try:
        img = Image.open(BytesIO(image_bytes))
        img.verify()  # raises on corrupt
        # Re-open after verify (verify() exhausts the file handle)
        img = Image.open(BytesIO(image_bytes))
    except (DecompressionBombError, DecompressionBombWarning):
        # A pixel-count bomb (over MAX_IMAGE_PIXELS, or in the warning band now
        # promoted to an error) — reject as oversized BEFORE any pixel
        # materialization, never crash with a MemoryError.
        return DamageReportRejected(
            status="rejected",
            error_reason="oversized",
            quality_flags=["decompression_bomb", "pixel_count_exceeded"],
        )
    except (UnidentifiedImageError, Exception):
        return DamageReportRejected(
            status="rejected",
            error_reason="corrupt_file",
            quality_flags=["unidentified_image"],
        )

    # #4 — pixel-count cap (PRIMARY guard, BLOCKER 1): reject when total pixels
    # exceed _MAX_IMAGE_PIXELS BEFORE img.convert('L') / np.asarray(...). Pillow's
    # built-in bomb ERROR only fires above ~2x the cap; in the band (MAX, 2*MAX] it
    # merely warns, so an explicit check here is REQUIRED — we never rely on Pillow's
    # error alone. img.size is available from a lazy open() without decoding pixels.
    w, h = img.size
    if w * h > _MAX_IMAGE_PIXELS:
        return DamageReportRejected(
            status="rejected",
            error_reason="oversized",
            quality_flags=["pixel_count_exceeded", f"pixels={w * h}"],
        )

    # #4 — dimension cap: reject an over-long edge BEFORE img.convert('L') /
    # np.array(...) so a crafted huge-dimension image never forces a large pixel
    # allocation. This runs after a successful open (so img.size is trustworthy)
    # but before any grayscale/array work below.
    long_edge = max(w, h)
    if long_edge > _MAX_LONG_EDGE_PX:
        return DamageReportRejected(
            status="rejected",
            error_reason="oversized",
            quality_flags=["dimensions_too_large", f"long_edge={long_edge}px"],
        )

    # Resolution check
    short_edge = min(w, h)
    if short_edge < _MIN_SHORT_EDGE_PX:
        return DamageReportNeedsReupload(
            status="needs_reupload",
            error_reason="blurry",  # resolution is a form of unusable image
            quality_flags=["resolution_too_low", f"short_edge={short_edge}px"],
        )

    # Convert to grayscale for brightness + blur metrics. Vectorized mean/std over
    # the numpy array (#4): no multi-million-element Python list — a large-but-legal
    # image is a constant-memory reduction, not a full materialization.
    gray = img.convert("L")
    import numpy as np  # noqa: PLC0415 — lazy import, only used here
    arr = np.asarray(gray, dtype=np.float64)

    # Brightness check (dark image)
    mean_brightness = float(arr.mean()) if arr.size else 0.0
    if mean_brightness < _MIN_MEAN_BRIGHTNESS:
        return DamageReportNeedsReupload(
            status="needs_reupload",
            error_reason="dark",
            quality_flags=["low_brightness", f"mean_brightness={mean_brightness:.1f}"],
        )

    # Blur check (stddev of pixel values — uniform image has near-zero stddev)
    stddev = float(arr.std()) if arr.size else 0.0
    if stddev < _MIN_BLUR_STDDEV:
        return DamageReportNeedsReupload(
            status="needs_reupload",
            error_reason="blurry",
            quality_flags=["low_detail", f"pixel_stddev={stddev:.2f}"],
        )

    return None  # passed all quality checks


# ---------------------------------------------------------------------------
# Validate callback — parses + guards VLM JSON output (§6.3)
# ---------------------------------------------------------------------------

def _build_validate_callback(expected_subject: str) -> Callable[[str], DamageReportOK]:
    """Return a validate(text) callable for complete_with_repair.

    The callback:
      1. parse_json_response → dict
      2. Check for forbidden metric fields (raises ValueError)
      3. Check dead_pixel_count invariant (raises ValueError if set on non-diagnostic)
      4. Build DamageReportBody (raises ValueError / ValidationError on schema fail)
      5. Check image_type matches expected_subject (raises ValueError on mismatch)
      6. Return DamageReportOK
    """
    def validate(text: str) -> DamageReportOK:
        data = llm.parse_json_response(text)

        # Guard: forbidden metric / fake-precision fields at ANY nesting depth (§6.3).
        # Pydantic silently drops unknown fields, so a nested key like
        # damage_categories.structural_crack.crack_length_mm passes model_validate
        # undetected unless we scan recursively before calling it.
        def _collect_forbidden(obj: object) -> list[str]:
            found: list[str] = []
            if isinstance(obj, dict):
                for key, val in obj.items():
                    if key in _FORBIDDEN_FIELDS or _FORBIDDEN_FIELD_RE.match(key):
                        found.append(key)
                    found.extend(_collect_forbidden(val))
            elif isinstance(obj, list):
                for item in obj:
                    found.extend(_collect_forbidden(item))
            return found

        forbidden_found = _collect_forbidden(data)
        if forbidden_found:
            raise ValueError(
                f"Forbidden metric fields detected (no fake precision allowed): "
                f"{forbidden_found}. Remove these fields and use ordinal severity_ordinal only."
            )

        # Guard: dead_pixel_count must be null unless image_type is "diagnostic_capture"
        image_type = data.get("image_type", "")
        dead_pixel_count = data.get("dead_pixel_count")
        if dead_pixel_count is not None and image_type != "diagnostic_capture":
            raise ValueError(
                f"dead_pixel_count must be null for image_type='{image_type}'. "
                "Only set dead_pixel_count for diagnostic_capture images."
            )

        # Build the body (raises ValidationError → caught by complete_with_repair as ValueError)
        try:
            body = DamageReportBody.model_validate(data)
        except Exception as exc:
            raise ValueError(f"Schema validation failed: {exc}") from exc

        # Guard: image_type must match expected_subject
        if body.image_type != expected_subject:
            raise ValueError(
                f"Subject mismatch: expected '{expected_subject}' but model returned "
                f"image_type='{body.image_type}'. Wrong document uploaded."
            )

        return DamageReportOK(status="ok", report=body)

    return validate


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_damage_image(
    image_bytes: bytes, expected_subject: str
) -> VoltEdgeDamageReport:
    """Validate an image into a VoltEdgeDamageReport.

    Pipeline (§6.5 → §6.3 → §6.2):
      1. Quality gate (Pillow) — hard fail short-circuits before any VLM call.
      2. VLM + repair loop via complete_with_repair.
      3. Map to union — success → DamageReportOK; StructuredOutputError → needs_reupload.

    Args:
        image_bytes: Raw bytes of the uploaded image.
        expected_subject: One of "device_photo" | "receipt" | "serial_label" |
            "diagnostic_capture" — the document type the user claimed to upload.

    Returns:
        VoltEdgeDamageReport — one of DamageReportOK, DamageReportNeedsReupload,
        or DamageReportRejected.
    """
    # Step 1: quality gate — cheap Pillow checks, before any VLM call
    quality_result = _run_quality_gate(image_bytes, expected_subject)
    if quality_result is not None:
        return quality_result

    # Step 2: VLM + repair loop
    prompt = _VISION_USER_PROMPT_TEMPLATE.format(expected_subject=expected_subject)
    messages = llm.build_vision_messages(
        prompt, image_bytes, system=_VISION_SYSTEM_PROMPT
    )
    validate = _build_validate_callback(expected_subject)

    try:
        result: DamageReportOK = llm.complete_with_repair(
            messages,
            validate,
            vision=True,
            max_repairs=2,
        )
    except StructuredOutputError:
        # §6.3/§6.9: repair exhaustion → fail-closed as needs_reupload, NOT rejected
        return DamageReportNeedsReupload(
            status="needs_reupload",
            error_reason="blurry",  # conservative: image unclear enough VLM couldn't parse
            quality_flags=["structured_output_repair_exhausted"],
        )
    except ValueError as exc:
        # Wrong subject detected inside validate() after VLM succeeds
        err = str(exc)
        if "mismatch" in err.lower() or "wrong" in err.lower():
            return DamageReportNeedsReupload(
                status="needs_reupload",
                error_reason="wrong_subject",
                quality_flags=["subject_mismatch"],
            )
        # Other value errors → treat as repair failure
        return DamageReportNeedsReupload(
            status="needs_reupload",
            error_reason="blurry",
            quality_flags=["validation_error", str(exc)[:120]],
        )
    except Exception:
        # §0.7 / §6: unexpected VLM/provider/runtime error (network, provider 5xx,
        # timeout, SDK crash) — must fail-closed, never propagate as HTTP 500.
        return DamageReportNeedsReupload(
            status="needs_reupload",
            error_reason="blurry",
            quality_flags=["validator_unavailable"],
        )

    # Step 3: result is already DamageReportOK from validate()
    # unknown component is surfaced faithfully — no guessing here
    return result
