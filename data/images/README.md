# Test images

Sample images that exercise the visual validator (assignment §Data) across the
three required states. Use them against the live system — upload via the chat UI
at <http://localhost:8000/> or `POST /claims/{id}/images`.

| State | File | Source | Expected validator signal |
|---|---|---|---|
| **Damaged** | `broken-charger.webp` | web-sourced | findings present, ordinal severity |
| **Damaged** | `chargepoint-charger-scratches.webp` | web-sourced | cosmetic findings, ordinal severity |
| **Damaged** | `chargepoint-home-flex-level-2-exploded-last-night-during-v0-ir2gax7n1x4g1.webp` | web-sourced | findings present (severe) |
| **Normal** | `normal-intact-charger.png` | synthetic (generated) | no damage findings |
| **Invalid / Random** | `invalid-random-noise.png` | synthetic (generated) | `needs_reupload` or `rejected` (not a device) |

The `Normal` and `Invalid` fixtures are programmatically generated (license-clean,
no third-party rights) — the brief permits created or web-sourced images. Swap in
real photos if you prefer higher fidelity for the `Normal` case.
