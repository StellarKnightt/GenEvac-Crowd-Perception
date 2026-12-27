# Crowd-Risk Annotation Protocol & Pilot Dataset Summary (Phase 6.3)

## 1. Approved Four-Level Risk Taxonomy
| Label | Approved Definition |
|---|---|
| **`Normal`** | Low density, stable movement, unrestricted flow |
| **`Moderate`** | Increasing density, minor congestion, relatively stable flow |
| **`Dense`** | High density, restricted movement, reduced mobility (smoothly moving dense crowds remain `Dense`) |
| **`Risky`** | Critical congestion combined with dangerous or unstable motion patterns |

**Separate Non-Risk Outcomes:**
- **`Unassessable`:** Insufficient visual or technical evidence (occlusion `> 20%`, blur, low light, `< 80%` valid frames).
- **`Abstained` (`label = null`, `abstained = true`):** Footage is visible, but risk class is genuinely ambiguous.
- **`Excluded` (Manifest-level):** Out-of-scope footage (e.g., HERMES pre-run waiting) filtered out in `pilot_clip_manifest.json`, never labelled `Unassessable`.

---

## 2. Controlled Evidence Codes
- **Normal:** `E_LOW_PACKING`, `E_FREE_FLOW`
- **Moderate:** `E_MOD_PACKING`, `E_ORDINARY_QUEUE`
- **Dense:** `E_HIGH_PACKING`, `E_RESTRICTED_MOBILITY`
- **Risky (Mandatory Dual-Condition Rule):** Requires `E_CRIT_CONGESTION` **AND** at least one instability code:
  - Sustained (`>= 50%` of 5s window / `>= 2.5s`): `E_STOP_GO_SHOCK`, `E_CRUSH_PUSH`, `E_CONFLICT_TURBULENCE`
  - Acute (in already critically congested crowd, explicit pre-incident note required): `E_FALL_BLOCKAGE`

---

## 3. Pilot Manifest & ROI `v1.0`
- **Windowing:** `5.0s` duration, `2.5s` stride (`[start_time_s, end_time_s)`, `[start_frame, end_frame)`).
- **Totals:** `137` unique video-camera windows across `7` segments → `195` zone-window records (`roi_version = "v1.0"`).
- **Files:**
  - `runs/module_a/phase6/pilot_manifest/roi_definitions_v1_0.json`
  - `runs/module_a/phase6/pilot_manifest/pilot_annotation_manifest.csv`
  - `runs/module_a/phase6/pilot_annotations/pilot_annotations.sqlite` (`243` revision rows across `195` records; `annotator_id = "annotator_01"`)
  - `runs/module_a/phase6/pilot_annotations/exports/pilot_annotations.{csv,jsonl}`

## 4. Audit & Known Annotation Limitations
- **Audit Status:** Passed (`195/195` saved, `0` pending, `0` Risky dual-condition violations, `0` export parity mismatches).
- **Limitations:** Single-annotator pilot (`annotator_01`, no multi-rater κ/α yet); all `14` `Risky` records come from `HERMES ao-240-400`; `PETS-2009` uses approximate `7.0 FPS` timing.

