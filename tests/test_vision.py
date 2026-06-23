"""Tests for app/vision/validator.py — TDD-first, all VLM calls mocked.

Each test is written against the acceptance criteria in brief-D-vision.md.
Images are built in-memory with Pillow (no fixture files needed).
"""

import json
from io import BytesIO

import pytest
from PIL import Image

from app.schemas.damage_report import (
    DamageReportNeedsReupload,
    DamageReportOK,
    DamageReportRejected,
)
from app.schemas.enums import ComponentEnum, SeverityOrdinal


# ---------------------------------------------------------------------------
# Helpers — build synthetic images in-memory
# ---------------------------------------------------------------------------

def _jpeg_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_black_image(w: int = 640, h: int = 480) -> bytes:
    """All-black image — triggers 'dark' quality flag."""
    return _jpeg_bytes(Image.new("RGB", (w, h), (0, 0, 0)))


def _make_small_image(w: int = 40, h: int = 40) -> bytes:
    """Tiny image — triggers 'resolution' quality flag."""
    return _jpeg_bytes(Image.new("RGB", (w, h), (200, 200, 200)))


def _make_uniform_image(w: int = 640, h: int = 480) -> bytes:
    """Uniform mid-gray image — triggers 'blurry' quality flag (zero variance)."""
    return _jpeg_bytes(Image.new("RGB", (w, h), (128, 128, 128)))


def _make_normal_image(w: int = 640, h: int = 480) -> bytes:
    """Normal-looking image with enough detail/brightness to pass quality gate."""
    # Create a checkerboard-ish pattern with good brightness variation
    img = Image.new("RGB", (w, h), (200, 200, 200))
    # Add some dark patches for variance (blur metric)
    pixels = img.load()
    for y in range(h):
        for x in range(w):
            if (x // 20 + y // 20) % 2 == 0:
                pixels[x, y] = (50, 50, 50)
    return _jpeg_bytes(img)


# ---------------------------------------------------------------------------
# Canned VLM JSON payloads
# ---------------------------------------------------------------------------

CANNED_OK_DEVICE_PHOTO = json.dumps({
    "image_type": "device_photo",
    "detected_component": "led_display_touchscreen",
    "damage_categories": {
        "structural_crack": {"present": True, "confidence": 0.85, "evidence": "visible crack across top-left", "severity_ordinal": "high"},
        "cosmetic_only": {"present": False, "confidence": 0.1, "evidence": "", "severity_ordinal": "none"},
        "dead_pixels": {"present": False, "confidence": 0.05, "evidence": "", "severity_ordinal": "none"},
        "backlight_failure": {"present": False, "confidence": 0.05, "evidence": "", "severity_ordinal": "none"},
        "liquid_indicator": {"present": False, "confidence": 0.05, "evidence": "", "severity_ordinal": "none"},
        "corrosion": {"present": False, "confidence": 0.05, "evidence": "", "severity_ordinal": "none"},
        "burn_fire": {"present": False, "confidence": 0.05, "evidence": "", "severity_ordinal": "none"},
        "broken_seal_tampering": {"present": False, "confidence": 0.05, "evidence": "", "severity_ordinal": "none"},
        "debris_infestation": {"present": False, "confidence": 0.05, "evidence": "", "severity_ordinal": "none"},
    },
    "dead_pixel_count": None,
    "receipt_ocr": {"merchant": None, "purchase_date": None, "amount": None, "raw_text": "", "confidence": 0.0},
    "serial_ocr": {"serial": None, "raw_text": "", "confidence": 0.0},
    "quality": {"blur_score": 0.8, "exposure_ok": True, "resolution_ok": True, "subject_in_frame": True, "occlusion": False},
    "overall_confidence": 0.82,
    "provenance": {"exif_present": True, "recapture_suspected": False, "source_match": "consistent"},
})

CANNED_WRONG_SUBJECT = json.dumps({
    "image_type": "receipt",
    "detected_component": "unknown",
    "damage_categories": {
        "structural_crack": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "cosmetic_only": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "dead_pixels": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "backlight_failure": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "liquid_indicator": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "corrosion": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "burn_fire": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "broken_seal_tampering": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "debris_infestation": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
    },
    "dead_pixel_count": None,
    "receipt_ocr": {"merchant": "BestBuy", "purchase_date": "2024-01-15", "amount": 299.99, "raw_text": "receipt text here", "confidence": 0.9},
    "serial_ocr": {"serial": None, "raw_text": "", "confidence": 0.0},
    "quality": {"blur_score": 0.9, "exposure_ok": True, "resolution_ok": True, "subject_in_frame": True, "occlusion": False},
    "overall_confidence": 0.7,
    "provenance": {"exif_present": False, "recapture_suspected": False, "source_match": "unknown"},
})

CANNED_UNKNOWN_COMPONENT = json.dumps({
    "image_type": "device_photo",
    "detected_component": "unknown",
    "damage_categories": {
        "structural_crack": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "cosmetic_only": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "dead_pixels": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "backlight_failure": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "liquid_indicator": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "corrosion": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "burn_fire": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "broken_seal_tampering": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "debris_infestation": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
    },
    "dead_pixel_count": None,
    "receipt_ocr": {"merchant": None, "purchase_date": None, "amount": None, "raw_text": "", "confidence": 0.0},
    "serial_ocr": {"serial": None, "raw_text": "", "confidence": 0.0},
    "quality": {"blur_score": 0.7, "exposure_ok": True, "resolution_ok": True, "subject_in_frame": True, "occlusion": False},
    "overall_confidence": 0.4,
    "provenance": {"exif_present": True, "recapture_suspected": False, "source_match": "unknown"},
})

# Has a smuggled metric field — should trigger repair loop
CANNED_WITH_METRIC_FIELD = json.dumps({
    "image_type": "device_photo",
    "detected_component": "led_display_touchscreen",
    "crack_length_mm": 12.5,  # forbidden metric field
    "damage_categories": {
        "structural_crack": {"present": True, "confidence": 0.8, "evidence": "crack", "severity_ordinal": "med"},
        "cosmetic_only": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "dead_pixels": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "backlight_failure": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "liquid_indicator": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "corrosion": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "burn_fire": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "broken_seal_tampering": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "debris_infestation": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
    },
    "dead_pixel_count": None,
    "receipt_ocr": {"merchant": None, "purchase_date": None, "amount": None, "raw_text": "", "confidence": 0.0},
    "serial_ocr": {"serial": None, "raw_text": "", "confidence": 0.0},
    "quality": {"blur_score": 0.8, "exposure_ok": True, "resolution_ok": True, "subject_in_frame": True, "occlusion": False},
    "overall_confidence": 0.8,
    "provenance": {"exif_present": True, "recapture_suspected": False, "source_match": "consistent"},
})


# ---------------------------------------------------------------------------
# 1. Too-dark image → needs_reupload with error_reason="dark" (no VLM call)
# ---------------------------------------------------------------------------

def test_dark_image_needs_reupload_no_vlm_call(monkeypatch):
    """All-black image must short-circuit at quality gate, no VLM call made."""
    vlm_called = []

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        vlm_called.append(True)
        raise AssertionError("VLM should not be called for dark image")

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_black_image(), "device_photo")

    assert isinstance(result, DamageReportNeedsReupload)
    assert result.status == "needs_reupload"
    assert result.error_reason == "dark"
    assert len(vlm_called) == 0


# ---------------------------------------------------------------------------
# 2. Too-small image → needs_reupload (resolution flag, no VLM call)
# ---------------------------------------------------------------------------

def test_small_image_needs_reupload_no_vlm_call(monkeypatch):
    """Low-resolution image must short-circuit at quality gate."""
    vlm_called = []

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        vlm_called.append(True)
        raise AssertionError("VLM should not be called for tiny image")

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_small_image(), "device_photo")

    assert isinstance(result, DamageReportNeedsReupload)
    assert result.status == "needs_reupload"
    # resolution flag must be present
    assert any("resolution" in flag for flag in result.quality_flags)
    assert len(vlm_called) == 0


# ---------------------------------------------------------------------------
# 3. Blurry image → needs_reupload with error_reason="blurry" (no VLM call)
# ---------------------------------------------------------------------------

def test_blurry_image_needs_reupload_no_vlm_call(monkeypatch):
    """Uniform (zero-variance) image should be flagged as blurry at quality gate."""
    vlm_called = []

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        vlm_called.append(True)
        raise AssertionError("VLM should not be called for blurry image")

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_uniform_image(), "device_photo")

    assert isinstance(result, DamageReportNeedsReupload)
    assert result.status == "needs_reupload"
    assert result.error_reason == "blurry"
    assert len(vlm_called) == 0


# ---------------------------------------------------------------------------
# 4. Wrong subject: canned VLM says "receipt" but expected "device_photo"
# ---------------------------------------------------------------------------

def test_wrong_subject_needs_reupload(monkeypatch):
    """VLM returns image_type='receipt' but expected_subject='device_photo'."""
    call_count = [0]

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        call_count[0] += 1
        return validate(CANNED_WRONG_SUBJECT)

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )
    monkeypatch.setattr(
        "app.llm.openrouter_client.build_vision_messages",
        lambda prompt, image_bytes, **kwargs: [{"role": "user", "content": prompt}],
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_normal_image(), "device_photo")

    assert isinstance(result, DamageReportNeedsReupload)
    assert result.status == "needs_reupload"
    assert result.error_reason == "wrong_subject"


# ---------------------------------------------------------------------------
# 5. Good image + valid canned VLM JSON → DamageReportOK
# ---------------------------------------------------------------------------

def test_good_image_returns_ok(monkeypatch):
    """Normal image with valid VLM JSON → DamageReportOK, ordinal findings."""

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        return validate(CANNED_OK_DEVICE_PHOTO)

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )
    monkeypatch.setattr(
        "app.llm.openrouter_client.build_vision_messages",
        lambda prompt, image_bytes, **kwargs: [{"role": "user", "content": prompt}],
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_normal_image(), "device_photo")

    assert isinstance(result, DamageReportOK)
    assert result.status == "ok"
    # ordinal finding check
    crack = result.report.damage_categories.structural_crack
    assert isinstance(crack.severity_ordinal, SeverityOrdinal)
    assert crack.severity_ordinal == SeverityOrdinal.HIGH
    # dead_pixel_count must be None for non-diagnostic image
    assert result.report.dead_pixel_count is None


# ---------------------------------------------------------------------------
# 6. Repair exhaustion → needs_reupload (fail-closed), VLM called 1+max_repairs times
# ---------------------------------------------------------------------------

def test_repair_exhaustion_needs_reupload(monkeypatch):
    """Malformed VLM output every attempt → repair loop exhausts → needs_reupload."""
    from app.llm.openrouter_client import StructuredOutputError

    call_count = [0]
    max_repairs = 2

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=max_repairs):
        # Simulate 1 + max_repairs calls then raise StructuredOutputError
        for _ in range(1 + max_repairs):
            call_count[0] += 1
        raise StructuredOutputError("Exhausted after 3 attempts")

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )
    monkeypatch.setattr(
        "app.llm.openrouter_client.build_vision_messages",
        lambda prompt, image_bytes, **kwargs: [{"role": "user", "content": prompt}],
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_normal_image(), "device_photo")

    assert isinstance(result, DamageReportNeedsReupload)
    assert result.status == "needs_reupload"
    assert any("structured_output_repair_exhausted" in flag for flag in result.quality_flags)
    # VLM was invoked (complete_with_repair was called)
    assert call_count[0] >= 1 + max_repairs


# ---------------------------------------------------------------------------
# 7. Unknown component → DamageReportOK with detected_component==UNKNOWN
# ---------------------------------------------------------------------------

def test_unknown_component_surfaced_faithfully(monkeypatch):
    """VLM returns detected_component='unknown' → DamageReportOK with UNKNOWN."""

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        return validate(CANNED_UNKNOWN_COMPONENT)

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )
    monkeypatch.setattr(
        "app.llm.openrouter_client.build_vision_messages",
        lambda prompt, image_bytes, **kwargs: [{"role": "user", "content": prompt}],
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_normal_image(), "device_photo")

    assert isinstance(result, DamageReportOK)
    assert result.status == "ok"
    assert result.report.detected_component == ComponentEnum.UNKNOWN


# ---------------------------------------------------------------------------
# 8. Corrupt/non-image bytes → DamageReportRejected with error_reason="corrupt_file"
# ---------------------------------------------------------------------------

def test_corrupt_bytes_rejected():
    """Non-image bytes should be rejected at quality gate (no VLM call)."""
    from app.vision.validator import validate_damage_image

    result = validate_damage_image(b"this is not an image", "device_photo")

    assert isinstance(result, DamageReportRejected)
    assert result.status == "rejected"
    assert result.error_reason == "corrupt_file"


# ---------------------------------------------------------------------------
# 9. Metric field smuggled in VLM output → validate() raises ValueError,
#    triggering repair. This tests that our validate() callback correctly
#    rejects forbidden metric fields.
# ---------------------------------------------------------------------------

def test_metric_field_rejected_in_validate(monkeypatch):
    """VLM output with crack_length_mm should fail validate() with ValueError."""
    from app.vision.validator import _build_validate_callback

    validate = _build_validate_callback(expected_subject="device_photo")

    with pytest.raises(ValueError, match=r".*_mm|.*_pct|metric|forbidden"):
        validate(CANNED_WITH_METRIC_FIELD)


# ---------------------------------------------------------------------------
# 10. dead_pixel_count must be null for non-diagnostic images
# ---------------------------------------------------------------------------

def test_dead_pixel_count_nonzero_on_non_diagnostic_rejected(monkeypatch):
    """dead_pixel_count set for non-diagnostic image → validate() raises ValueError."""
    from app.vision.validator import _build_validate_callback

    # Canned output with dead_pixel_count set for a device_photo (not diagnostic)
    bad_payload = json.loads(CANNED_OK_DEVICE_PHOTO)
    bad_payload["dead_pixel_count"] = 42
    bad_payload["image_type"] = "device_photo"

    validate = _build_validate_callback(expected_subject="device_photo")

    with pytest.raises(ValueError, match=r"dead_pixel_count"):
        validate(json.dumps(bad_payload))


# ---------------------------------------------------------------------------
# 11. R3-M1: Nested metric field inside damage_categories must be rejected
#     (guard must be recursive — not just top-level keys)
# ---------------------------------------------------------------------------

# VLM output with a forbidden metric field nested inside damage_categories.*
CANNED_WITH_NESTED_METRIC_FIELD = json.dumps({
    "image_type": "device_photo",
    "detected_component": "led_display_touchscreen",
    "damage_categories": {
        "structural_crack": {
            "present": True,
            "confidence": 0.85,
            "evidence": "crack across top-left",
            "severity_ordinal": "high",
            "crack_length_mm": 47.2,  # forbidden nested metric field — must be rejected
        },
        "cosmetic_only": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "dead_pixels": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "backlight_failure": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "liquid_indicator": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "corrosion": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "burn_fire": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "broken_seal_tampering": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
        "debris_infestation": {"present": False, "confidence": 0.0, "evidence": "", "severity_ordinal": "none"},
    },
    "dead_pixel_count": None,
    "receipt_ocr": {"merchant": None, "purchase_date": None, "amount": None, "raw_text": "", "confidence": 0.0},
    "serial_ocr": {"serial": None, "raw_text": "", "confidence": 0.0},
    "quality": {"blur_score": 0.8, "exposure_ok": True, "resolution_ok": True, "subject_in_frame": True, "occlusion": False},
    "overall_confidence": 0.8,
    "provenance": {"exif_present": True, "recapture_suspected": False, "source_match": "consistent"},
})


def test_nested_metric_field_rejected_in_validate():
    """R3-M1: crack_length_mm nested inside damage_categories.structural_crack must
    raise ValueError — the guard must be recursive, not just top-level keys.

    Pydantic silently drops unknown fields, so without a recursive scan the
    fake-precision value passes undetected. This test locks in the fix.
    """
    from app.vision.validator import _build_validate_callback

    validate = _build_validate_callback(expected_subject="device_photo")

    with pytest.raises(ValueError, match=r".*_mm|.*_pct|metric|forbidden"):
        validate(CANNED_WITH_NESTED_METRIC_FIELD)


def test_nested_metric_field_causes_repair_exhaustion_then_needs_reupload(monkeypatch):
    """R3-M1 end-to-end: VLM always returns nested metric field → validate() rejects
    every attempt → repair loop exhausts → needs_reupload (fail-closed §6.3/§6.9).
    """
    from app.llm.openrouter_client import StructuredOutputError

    call_count = [0]

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        # Simulate the repair loop calling validate() for each attempt then exhausting
        for _ in range(1 + max_repairs):
            call_count[0] += 1
            try:
                validate(CANNED_WITH_NESTED_METRIC_FIELD)
            except ValueError:
                pass  # validate correctly rejects — loop would normally re-prompt
        raise StructuredOutputError("Exhausted after 3 attempts")

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )
    monkeypatch.setattr(
        "app.llm.openrouter_client.build_vision_messages",
        lambda prompt, image_bytes, **kwargs: [{"role": "user", "content": prompt}],
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_normal_image(), "device_photo")

    assert isinstance(result, DamageReportNeedsReupload)
    assert result.status == "needs_reupload"
    assert any("structured_output_repair_exhausted" in flag for flag in result.quality_flags)
    # validate was called once per repair attempt
    assert call_count[0] >= 3


# ---------------------------------------------------------------------------
# 12. R6-3: Unexpected VLM/provider/runtime exception must not propagate —
#     validator must fail-closed as needs_reupload (§0.7 / §6)
# ---------------------------------------------------------------------------

def test_vlm_runtime_error_fails_closed_as_needs_reupload(monkeypatch):
    """R6-3: complete_with_repair raises RuntimeError('provider 503') →
    validate_damage_image() must NOT raise — must return DamageReportNeedsReupload
    with status=='needs_reupload' and quality_flags containing 'validator_unavailable'.
    """

    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        raise RuntimeError("provider 503")

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )
    monkeypatch.setattr(
        "app.llm.openrouter_client.build_vision_messages",
        lambda prompt, image_bytes, **kwargs: [{"role": "user", "content": prompt}],
    )

    from app.vision.validator import validate_damage_image

    # Must not raise — any unhandled exception is a test failure
    result = validate_damage_image(_make_normal_image(), "device_photo")

    assert isinstance(result, DamageReportNeedsReupload), (
        f"Expected DamageReportNeedsReupload, got {type(result).__name__}"
    )
    assert result.status == "needs_reupload"
    assert "validator_unavailable" in result.quality_flags, (
        f"Expected 'validator_unavailable' in quality_flags, got {result.quality_flags}"
    )


# ---------------------------------------------------------------------------
# 13. #4: oversized image (huge dimensions) → DamageReportRejected("oversized")
#     BEFORE grayscale conversion / pixel allocation (decompression-bomb guard).
# ---------------------------------------------------------------------------

def _make_oversized_image(w: int = 13000, h: int = 300) -> bytes:
    """A small-byte but huge-dimension image (long edge over the cap).

    A 13000x300 solid image compresses to a tiny PNG yet declares a long edge well
    past _MAX_LONG_EDGE_PX — the cheap, deterministic stand-in for a decompression
    bomb (small download, large in-memory footprint if naively decoded). The short
    edge (300px) clears the resolution gate so the long-edge cap is what fires."""
    return _png_bytes(Image.new("RGB", (w, h), (128, 128, 128)))


def test_oversized_image_rejected_before_allocation(monkeypatch):
    """#4: an image whose long edge exceeds _MAX_LONG_EDGE_PX must be rejected as
    'oversized' BEFORE img.convert('L') / np.array(...) — so a crafted bomb never
    forces a large pixel allocation. We trip-wire convert(): if it runs, the
    dimension guard fired too late."""
    from app.vision import validator as val_mod

    original_convert = Image.Image.convert

    def _tripwire_convert(self, *args, **kwargs):
        raise AssertionError(
            "img.convert() was reached for an oversized image — the dimension "
            "guard must short-circuit BEFORE any grayscale/pixel allocation"
        )

    monkeypatch.setattr(Image.Image, "convert", _tripwire_convert)

    result = val_mod.validate_damage_image(_make_oversized_image(), "device_photo")

    # Restore so the assertion below (and other tests) are unaffected.
    monkeypatch.setattr(Image.Image, "convert", original_convert)

    assert isinstance(result, DamageReportRejected), (
        f"Expected DamageReportRejected, got {type(result).__name__}"
    )
    assert result.status == "rejected"
    assert result.error_reason == "oversized"


def test_decompression_bomb_pixel_cap_does_not_crash(monkeypatch):
    """#4: Pillow's MAX_IMAGE_PIXELS guard must turn a pixel-bomb into a clean
    'oversized' rejection (or needs_reupload), never a MemoryError / unhandled
    crash. The long-edge guard already covers the crafted fixture; this asserts the
    pipeline NEVER raises on it."""
    from app.vision.validator import validate_damage_image

    # Must not raise — any unhandled exception is a test failure.
    result = validate_damage_image(_make_oversized_image(), "device_photo")
    assert result.status in ("rejected", "needs_reupload")


def _make_warning_band_image() -> bytes:
    """A pixel-bomb in Pillow's WARNING band: w*h in (_MAX_IMAGE_PIXELS,
    2*_MAX_IMAGE_PIXELS], long edge UNDER _MAX_LONG_EDGE_PX.

    9000x5000 = 45M pixels — above _MAX_IMAGE_PIXELS (40M) but below 2x (80M), so
    Pillow only emits a DecompressionBombWarning (NOT a DecompressionBombError) and
    would otherwise proceed into convert()/asarray() and materialize the pixels.
    Long edge 9000 < _MAX_LONG_EDGE_PX (12000) so the dimension guard does NOT catch
    it — ONLY the explicit pixel-count cap does. Solid color → tiny PNG on disk."""
    return _png_bytes(Image.new("RGB", (9000, 5000), (128, 128, 128)))


def test_warning_band_pixel_bomb_rejected_before_allocation(monkeypatch):
    """BLOCKER 1 (#4): an image in Pillow's warning band (MAX < w*h <= 2*MAX) with a
    long edge UNDER the dimension cap must STILL be rejected as 'oversized' BEFORE
    img.convert('L') / np.asarray(...). Relying on Pillow's bomb ERROR alone misses
    this band (it only warns, then proceeds). An explicit pixel-count check must fire
    first. We trip-wire convert(): if it runs, the pixel-count guard fired too late."""
    from app.vision import validator as val_mod

    # Sanity: the fixture is genuinely in the band and under the long-edge cap, so
    # neither the bomb ERROR nor the dimension guard would catch it — only the
    # explicit pixel-count cap can.
    w, h = 9000, 5000
    assert val_mod._MAX_IMAGE_PIXELS < w * h <= 2 * val_mod._MAX_IMAGE_PIXELS
    assert max(w, h) <= val_mod._MAX_LONG_EDGE_PX

    original_convert = Image.Image.convert

    def _tripwire_convert(self, *args, **kwargs):
        raise AssertionError(
            "img.convert() was reached for a warning-band pixel bomb — the explicit "
            "pixel-count cap must short-circuit BEFORE any grayscale/pixel allocation"
        )

    monkeypatch.setattr(Image.Image, "convert", _tripwire_convert)

    result = val_mod.validate_damage_image(_make_warning_band_image(), "device_photo")

    monkeypatch.setattr(Image.Image, "convert", original_convert)

    assert isinstance(result, DamageReportRejected), (
        f"Expected DamageReportRejected, got {type(result).__name__}"
    )
    assert result.status == "rejected"
    assert result.error_reason == "oversized"


def test_warning_band_pixel_bomb_does_not_crash():
    """BLOCKER 1 (#4) end-to-end: a warning-band pixel bomb must produce a clean
    'oversized' rejection, never a MemoryError / unhandled crash, with convert()
    left intact (real pipeline)."""
    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_warning_band_image(), "device_photo")
    assert isinstance(result, DamageReportRejected)
    assert result.status == "rejected"
    assert result.error_reason == "oversized"


def test_normal_image_still_passes_quality_gate_after_vectorization(monkeypatch):
    """#4 regression: replacing the Python-list mean/std with vectorized numpy
    mean/std must NOT change the pass/fail decision for a normal image — a good
    image still reaches the VLM (quality gate returns None)."""
    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        return validate(CANNED_OK_DEVICE_PHOTO)

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )
    monkeypatch.setattr(
        "app.llm.openrouter_client.build_vision_messages",
        lambda prompt, image_bytes, **kwargs: [{"role": "user", "content": prompt}],
    )

    from app.vision.validator import validate_damage_image

    result = validate_damage_image(_make_normal_image(), "device_photo")
    assert isinstance(result, DamageReportOK)


def test_vlm_provider_timeout_fails_closed_as_needs_reupload(monkeypatch):
    """MINOR (#9): a PROVIDER TIMEOUT raised by the VLM seam must fail-closed to
    needs_reupload (not propagate / hang). This is the validator-side end-to-end
    proof that the LLM client timeout (settings.llm_timeout_seconds) surfaces as an
    exception the validator's broad except converts to the fail-closed path."""
    def fake_complete_with_repair(messages, validate, *, vision=False, smart=False, max_repairs=2, **kwargs):
        # A real timeout exception (what the SDK surfaces against a hung provider).
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(
        "app.llm.openrouter_client.complete_with_repair",
        fake_complete_with_repair,
    )
    monkeypatch.setattr(
        "app.llm.openrouter_client.build_vision_messages",
        lambda prompt, image_bytes, **kwargs: [{"role": "user", "content": prompt}],
    )

    from app.vision.validator import validate_damage_image

    # Must not raise / hang — any unhandled exception is a test failure.
    result = validate_damage_image(_make_normal_image(), "device_photo")
    assert isinstance(result, DamageReportNeedsReupload)
    assert result.status == "needs_reupload"
    assert "validator_unavailable" in result.quality_flags
