"""Backend for GenEvac Phase 6.3.2 single-annotator pilot interface."""
from __future__ import annotations

import json
import sqlite3
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_CSV = ROOT_DIR / "runs" / "module_a" / "phase6" / "pilot_manifest" / "pilot_annotation_manifest.csv"
DEFAULT_ROI_JSON = ROOT_DIR / "runs" / "module_a" / "phase6" / "pilot_manifest" / "roi_definitions_v1_0.json"
DEFAULT_DB_PATH = ROOT_DIR / "runs" / "module_a" / "phase6" / "pilot_annotations" / "pilot_annotations.sqlite"
DEFAULT_EXPORT_DIR = ROOT_DIR / "runs" / "module_a" / "phase6" / "pilot_annotations" / "exports"

SINGLE_ANNOTATOR_ID = "annotator_01"

RISK_LABELS = ("Normal", "Moderate", "Dense", "Risky")
OUTCOME_OPTIONS = ("Normal", "Moderate", "Dense", "Risky", "Unassessable", "Abstain / Uncertain")
CONFIDENCE_LEVELS = ("High", "Medium", "Low")

EVIDENCE_BY_CLASS: dict[str, tuple[str, ...]] = {
    "Normal": ("E_LOW_PACKING", "E_FREE_FLOW"),
    "Moderate": ("E_MOD_PACKING", "E_ORDINARY_QUEUE"),
    "Dense": ("E_HIGH_PACKING", "E_RESTRICTED_MOBILITY"),
    "Risky": (
        "E_CRIT_CONGESTION",
        "E_STOP_GO_SHOCK",
        "E_CRUSH_PUSH",
        "E_CONFLICT_TURBULENCE",
        "E_FALL_BLOCKAGE",
    ),
}
RISKY_INSTABILITY_CODES = (
    "E_STOP_GO_SHOCK",
    "E_CRUSH_PUSH",
    "E_CONFLICT_TURBULENCE",
    "E_FALL_BLOCKAGE",
)

UNASSESSABLE_REASONS = (
    "severe_occlusion",
    "motion_blur_or_low_light",
    "corrupted_or_frozen_frames",
    "insufficient_visible_duration",
)

ABSTENTION_REASONS = (
    "boundary_normal_moderate",
    "boundary_moderate_dense",
    "borderline_dense_vs_risky_instability",
    "mixed_roi_conflicting_cues",
    "insufficient_evidence_for_code",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_pilot_manifest(manifest_csv: Path = DEFAULT_MANIFEST_CSV) -> pd.DataFrame:
    """Load the approved pilot annotation manifest in read-only fashion."""
    df = pd.read_csv(manifest_csv)
    df["viewer_mask_regions_parsed"] = df["viewer_mask_regions"].apply(json.loads)
    return df


def load_roi_definitions(roi_json: Path = DEFAULT_ROI_JSON) -> dict[str, Any]:
    """Load frozen ROI v1.0 definitions."""
    with open(roi_json, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_mask_regions(frame_bgr: np.ndarray, mask_regions: list[dict[str, Any]]) -> np.ndarray:
    """Apply mandatory blind masks (e.g. UMN y < 30 banner) in-place on a frame copy."""
    if not mask_regions:
        return frame_bgr
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    for m in mask_regions:
        x0 = max(0, int(m["x_min"]))
        y0 = max(0, int(m["y_min"]))
        x1 = min(w, int(m["x_max"]))
        y1 = min(h, int(m["y_max"]))
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = 0
    return out


class WindowFrameSource:
    """Controlled on-demand frame loader with a small bounded LRU cache and explicit release."""

    def __init__(
        self,
        record: dict[str, Any],
        root_dir: Path = ROOT_DIR,
        max_cached_frames: int = 32,
    ) -> None:
        self.record = record
        self.root_dir = root_dir
        self.max_cached_frames = max(1, int(max_cached_frames))
        self.start_frame = int(record["start_frame"])
        self.end_frame = int(record["end_frame"])
        self.num_frames = self.end_frame - self.start_frame
        self.fps = float(record["fps"])
        self.source_type = str(record["source_type"])
        self.source_path = self.root_dir / str(record["source_rel_path"])
        self.mask_regions: list[dict[str, Any]] = record.get("viewer_mask_regions_parsed") or json.loads(
            record.get("viewer_mask_regions", "[]")
        )

        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cap: cv2.VideoCapture | None = None
        self._next_cap_frame: int = -1
        self._frame_files: list[Path] = []

        if self.source_type == "frame_dir":
            self._frame_files = sorted(self.source_path.glob("*.jpg"))
            if len(self._frame_files) < self.end_frame:
                raise ValueError(f"Frame directory has fewer frames than {self.end_frame}: {self.source_path}")
        elif self.source_type == "video":
            self._cap = cv2.VideoCapture(str(self.source_path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video: {self.source_path}")
        else:
            raise ValueError(f"Unsupported source_type: {self.source_type}")

    def get_frame(self, local_idx: int) -> np.ndarray:
        """Return RGB frame at local window offset [0, num_frames), with mandatory mask applied."""
        if local_idx < 0 or local_idx >= self.num_frames:
            raise IndexError(f"local_idx {local_idx} out of range [0, {self.num_frames})")

        if local_idx in self._cache:
            self._cache.move_to_end(local_idx)
            return self._cache[local_idx]

        abs_frame = self.start_frame + local_idx
        if self.source_type == "frame_dir":
            bgr = cv2.imread(str(self._frame_files[abs_frame]))
            if bgr is None:
                raise RuntimeError(f"Failed to read image: {self._frame_files[abs_frame]}")
        else:
            assert self._cap is not None
            if self._next_cap_frame != abs_frame:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, abs_frame)
            ret, bgr = self._cap.read()
            if not ret or bgr is None:
                raise RuntimeError(f"Failed to read frame {abs_frame} from {self.source_path}")
            self._next_cap_frame = abs_frame + 1

        # Enforce mandatory mask before caching or returning to any UI/preview path
        masked_bgr = apply_mask_regions(bgr, self.mask_regions)
        rgb = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2RGB)

        self._cache[local_idx] = rgb
        if len(self._cache) > self.max_cached_frames:
            self._cache.popitem(last=False)
        return rgb

    def frame_timestamp_s(self, local_idx: int) -> float:
        return (self.start_frame + local_idx) / self.fps

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cache.clear()
        self._frame_files.clear()


def validate_annotation_input(
    outcome_choice: str,
    evidence_codes: list[str],
    confidence: str,
    reason: str,
    notes: str,
) -> tuple[str, str | None, bool, list[str]]:
    """
    Validate user annotation against Phase 6.3.1 / 6.3.2 rules.
    Returns (outcome_type, stored_label, abstained_bool, normalized_evidence_codes).
    """
    if outcome_choice not in OUTCOME_OPTIONS:
        raise ValueError(f"Invalid outcome choice: {outcome_choice}")
    if confidence not in CONFIDENCE_LEVELS:
        raise ValueError(f"Confidence is required ({CONFIDENCE_LEVELS}).")

    clean_codes = list(dict.fromkeys(evidence_codes))
    clean_reason = reason.strip()
    clean_notes = notes.strip()

    if outcome_choice == "Unassessable":
        if not clean_reason:
            raise ValueError("Unassessable requires an explicit reason.")
        if clean_codes:
            raise ValueError("Unassessable must not carry risk evidence codes.")
        return "unassessable", "Unassessable", False, []

    if outcome_choice == "Abstain / Uncertain":
        if not clean_reason:
            raise ValueError("Abstention requires an explicit reason.")
        if clean_codes:
            raise ValueError("Abstention must not carry risk evidence codes.")
        return "abstained", None, True, []

    # Assessable risk label
    allowed = set(EVIDENCE_BY_CLASS[outcome_choice])
    invalid = [c for c in clean_codes if c not in allowed]
    if invalid:
        raise ValueError(f"Evidence codes {invalid} are not valid for {outcome_choice}.")
    if not clean_codes:
        raise ValueError(f"{outcome_choice} requires at least one observable evidence code.")

    if outcome_choice == "Risky":
        if "E_CRIT_CONGESTION" not in clean_codes:
            raise ValueError("Risky requires E_CRIT_CONGESTION.")
        if not any(c in RISKY_INSTABILITY_CODES for c in clean_codes):
            raise ValueError("Risky requires at least one independent instability evidence code.")
        if "E_FALL_BLOCKAGE" in clean_codes and not clean_notes:
            raise ValueError(
                "E_FALL_BLOCKAGE requires an explicit note confirming critical congestion existed before the incident."
            )

    return "risk_label", outcome_choice, False, clean_codes


class AnnotationStore:
    """Persistent SQLite annotation store with full revision history and CSV/JSONL export."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS annotations (
                    record_id TEXT PRIMARY KEY,
                    window_id TEXT NOT NULL,
                    manifest_id TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    roi_version TEXT NOT NULL,
                    annotator_id TEXT NOT NULL,
                    outcome_type TEXT NOT NULL,
                    label TEXT,
                    evidence_codes_json TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    reason TEXT,
                    notes TEXT,
                    abstained INTEGER NOT NULL,
                    revision_number INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS annotation_revisions (
                    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id TEXT NOT NULL,
                    revision_number INTEGER NOT NULL,
                    annotator_id TEXT NOT NULL,
                    outcome_type TEXT NOT NULL,
                    label TEXT,
                    evidence_codes_json TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    reason TEXT,
                    notes TEXT,
                    abstained INTEGER NOT NULL,
                    saved_at TEXT NOT NULL
                )
                """
            )

    def save_annotation(
        self,
        manifest_row: dict[str, Any],
        outcome_choice: str,
        evidence_codes: list[str],
        confidence: str,
        reason: str = "",
        notes: str = "",
        annotator_id: str = SINGLE_ANNOTATOR_ID,
    ) -> dict[str, Any]:
        """Validate and save/update an annotation, appending to revision history."""
        outcome_type, stored_label, abstained, norm_codes = validate_annotation_input(
            outcome_choice=outcome_choice,
            evidence_codes=evidence_codes,
            confidence=confidence,
            reason=reason,
            notes=notes,
        )
        now = utc_now_iso()
        codes_json = json.dumps(norm_codes)
        clean_reason = reason.strip() or None
        clean_notes = notes.strip() or None
        record_id = str(manifest_row["record_id"])

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT revision_number, created_at FROM annotations WHERE record_id = ?",
                (record_id,),
            ).fetchone()

            if existing is None:
                rev = 1
                created_at = now
                conn.execute(
                    """
                    INSERT INTO annotations (
                        record_id, window_id, manifest_id, dataset, video_id, camera_id, zone_id,
                        roi_version, annotator_id, outcome_type, label, evidence_codes_json,
                        confidence, reason, notes, abstained, revision_number, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record_id,
                        str(manifest_row["window_id"]),
                        str(manifest_row["manifest_id"]),
                        str(manifest_row["dataset"]),
                        str(manifest_row["video_id"]),
                        str(manifest_row["camera_id"]),
                        str(manifest_row["zone_id"]),
                        str(manifest_row["roi_version"]),
                        annotator_id,
                        outcome_type,
                        stored_label,
                        codes_json,
                        confidence,
                        clean_reason,
                        clean_notes,
                        int(abstained),
                        rev,
                        created_at,
                        now,
                    ),
                )
            else:
                rev = int(existing["revision_number"]) + 1
                created_at = str(existing["created_at"])
                conn.execute(
                    """
                    UPDATE annotations
                    SET outcome_type = ?, label = ?, evidence_codes_json = ?, confidence = ?,
                        reason = ?, notes = ?, abstained = ?, revision_number = ?, updated_at = ?
                    WHERE record_id = ?
                    """,
                    (
                        outcome_type,
                        stored_label,
                        codes_json,
                        confidence,
                        clean_reason,
                        clean_notes,
                        int(abstained),
                        rev,
                        now,
                        record_id,
                    ),
                )

            conn.execute(
                """
                INSERT INTO annotation_revisions (
                    record_id, revision_number, annotator_id, outcome_type, label,
                    evidence_codes_json, confidence, reason, notes, abstained, saved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    rev,
                    annotator_id,
                    outcome_type,
                    stored_label,
                    codes_json,
                    confidence,
                    clean_reason,
                    clean_notes,
                    int(abstained),
                    now,
                ),
            )

        return self.get_annotation(record_id)  # type: ignore[return-value]

    def get_annotation(self, record_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM annotations WHERE record_id = ?", (record_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["evidence_codes"] = json.loads(d["evidence_codes_json"])
        d["abstained"] = bool(d["abstained"])
        return d

    def get_all_annotations(self) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM annotations ORDER BY record_id").fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            d["evidence_codes"] = json.loads(d["evidence_codes_json"])
            d["abstained"] = bool(d["abstained"])
            out[d["record_id"]] = d
        return out

    def get_revisions(self, record_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM annotation_revisions WHERE record_id = ? ORDER BY revision_number ASC",
                (record_id,),
            ).fetchall()
        res = []
        for r in rows:
            d = dict(r)
            d["evidence_codes"] = json.loads(d["evidence_codes_json"])
            d["abstained"] = bool(d["abstained"])
            res.append(d)
        return res

    def get_progress_counts(self, total_records: int) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT outcome_type, COUNT(*) AS cnt FROM annotations GROUP BY outcome_type"
            ).fetchall()
        counts = {"risk_label": 0, "unassessable": 0, "abstained": 0}
        for r in rows:
            counts[str(r["outcome_type"])] = int(r["cnt"])
        reviewed = counts["risk_label"] + counts["unassessable"] + counts["abstained"]
        pending = max(0, total_records - reviewed)
        return {
            "total": total_records,
            "reviewed": reviewed,
            "pending": pending,
            "labelled": counts["risk_label"],
            "unassessable": counts["unassessable"],
            "abstained": counts["abstained"],
        }

    def export_annotations(
        self,
        manifest_df: pd.DataFrame,
        export_dir: Path = DEFAULT_EXPORT_DIR,
    ) -> tuple[Path, Path]:
        """Export saved annotations joined with manifest timing/split metadata to CSV and JSONL."""
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        saved = self.get_all_annotations()

        records: list[dict[str, Any]] = []
        for _, mrow in manifest_df.iterrows():
            rid = str(mrow["record_id"])
            if rid not in saved:
                continue
            ann = saved[rid]
            records.append(
                {
                    "record_id": rid,
                    "window_id": str(mrow["window_id"]),
                    "manifest_id": str(mrow["manifest_id"]),
                    "dataset": str(mrow["dataset"]),
                    "video_id": str(mrow["video_id"]),
                    "camera_id": str(mrow["camera_id"]),
                    "zone_id": str(mrow["zone_id"]),
                    "split_group_id": str(mrow["split_group_id"]),
                    "roi_version": str(mrow["roi_version"]),
                    "roi_ref": str(mrow["roi_ref"]),
                    "start_time_s": float(mrow["start_time_s"]),
                    "end_time_s": float(mrow["end_time_s"]),
                    "start_frame": int(mrow["start_frame"]),
                    "end_frame": int(mrow["end_frame"]),
                    "annotator_id": ann["annotator_id"],
                    "outcome_type": ann["outcome_type"],
                    "label": ann["label"],
                    "evidence_codes": ann["evidence_codes"],
                    "confidence": ann["confidence"],
                    "abstained": ann["abstained"],
                    "reason": ann["reason"],
                    "notes": ann["notes"],
                    "revision_number": int(ann["revision_number"]),
                    "created_at": ann["created_at"],
                    "updated_at": ann["updated_at"],
                }
            )

        jsonl_path = export_dir / "pilot_annotations.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        csv_path = export_dir / "pilot_annotations.csv"
        csv_rows = []
        for rec in records:
            r_copy = dict(rec)
            r_copy["evidence_codes"] = ";".join(rec["evidence_codes"])
            csv_rows.append(r_copy)
        pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

        return csv_path, jsonl_path
