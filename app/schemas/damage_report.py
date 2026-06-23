"""VoltEdgeDamageReport — the visual validator's structured output.

Faithful to ARCHITECTURE.md §6.2: a top-level discriminated union on
`status`. Only `status="ok"` carries a `report`. Findings are ORDINAL
(`severity_ordinal`), never fake-precision metrics. `provenance` is derived from
the SEALED RAW artifact before sanitization (§6.4) — at P0 provenance is a stub
(anti-fraud is architecture-only) but the field is kept so the contract matches.
"""

from typing import Literal, Optional, Union

from pydantic import BaseModel, Field

from app.schemas.enums import ComponentEnum, SeverityOrdinal

# The nine damage categories, exactly as in spec §4 / §6.2.
DAMAGE_CATEGORIES: tuple[str, ...] = (
    "structural_crack",
    "cosmetic_only",
    "dead_pixels",
    "backlight_failure",
    "liquid_indicator",
    "corrosion",
    "burn_fire",
    "broken_seal_tampering",
    "debris_infestation",
)


class DamageFinding(BaseModel):
    """The {present, confidence, evidence, severity_ordinal} quadruple (§6.2)."""

    present: bool = False
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    evidence: str = ""
    severity_ordinal: SeverityOrdinal = SeverityOrdinal.NONE


class DamageCategories(BaseModel):
    structural_crack: DamageFinding = Field(default_factory=DamageFinding)
    cosmetic_only: DamageFinding = Field(default_factory=DamageFinding)
    dead_pixels: DamageFinding = Field(default_factory=DamageFinding)
    backlight_failure: DamageFinding = Field(default_factory=DamageFinding)
    liquid_indicator: DamageFinding = Field(default_factory=DamageFinding)
    corrosion: DamageFinding = Field(default_factory=DamageFinding)
    burn_fire: DamageFinding = Field(default_factory=DamageFinding)
    broken_seal_tampering: DamageFinding = Field(default_factory=DamageFinding)
    debris_infestation: DamageFinding = Field(default_factory=DamageFinding)


class ReceiptOCR(BaseModel):
    merchant: Optional[str] = None
    purchase_date: Optional[str] = None
    amount: Optional[float] = None
    raw_text: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class SerialOCR(BaseModel):
    serial: Optional[str] = None
    raw_text: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class Quality(BaseModel):
    blur_score: float = 0.0
    exposure_ok: bool = True
    resolution_ok: bool = True
    subject_in_frame: bool = True
    occlusion: bool = False


class Provenance(BaseModel):
    """Derived from SEALED RAW before sanitization (§6.4). Stub at P0."""

    exif_present: bool = True
    recapture_suspected: bool = False
    source_match: Literal["consistent", "inconsistent", "unknown"] = "unknown"


class DamageReportBody(BaseModel):
    image_type: Literal[
        "device_photo", "receipt", "serial_label", "diagnostic_capture"
    ]
    detected_component: ComponentEnum
    damage_categories: DamageCategories = Field(default_factory=DamageCategories)
    # `null` until a §6.6 guided test-pattern capture produces it; the engine
    # treats null as "count not established".
    dead_pixel_count: Optional[int] = None
    receipt_ocr: ReceiptOCR = Field(default_factory=ReceiptOCR)
    serial_ocr: SerialOCR = Field(default_factory=SerialOCR)
    quality: Quality = Field(default_factory=Quality)
    overall_confidence: float = Field(0.0, ge=0.0, le=1.0)
    provenance: Provenance = Field(default_factory=Provenance)


class DamageReportOK(BaseModel):
    status: Literal["ok"] = "ok"
    report: DamageReportBody


class DamageReportNeedsReupload(BaseModel):
    status: Literal["needs_reupload"] = "needs_reupload"
    error_reason: Literal[
        "blurry", "dark", "occluded", "wrong_subject",
        "unreadable_serial", "unreadable_receipt",
    ]
    quality_flags: list[str] = Field(default_factory=list)


class DamageReportRejected(BaseModel):
    status: Literal["rejected"] = "rejected"
    error_reason: Literal[
        "unsupported_media", "corrupt_file", "spoofed_capture", "policy_block",
        # #4: image exceeds the dimension / pixel cap (decompression-bomb guard) —
        # rejected at the quality gate before any large pixel allocation.
        "oversized",
    ]
    quality_flags: list[str] = Field(default_factory=list)


# Top-level discriminated union (§6.2).
VoltEdgeDamageReport = Union[
    DamageReportOK, DamageReportNeedsReupload, DamageReportRejected
]
