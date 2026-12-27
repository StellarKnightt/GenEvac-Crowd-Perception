"""Stage 5 automated test suite for GenEvac Phase 6.3.2 single-annotator interface."""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PHASE6_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE6_DIR.parents[1]
if str(PHASE6_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE6_DIR))

from annotator_backend import (
    DEFAULT_MANIFEST_CSV,
    DEFAULT_ROI_JSON,
    AnnotationStore,
    WindowFrameSource,
    load_pilot_manifest,
    load_roi_definitions,
)
from pilot_annotator_app import PilotAnnotatorApp


def run_tests() -> None:
    manifest_df = load_pilot_manifest(DEFAULT_MANIFEST_CSV)
    roi_defs = load_roi_definitions(DEFAULT_ROI_JSON)
    assert len(manifest_df) == 195
    assert manifest_df["window_id"].nunique() == 137

    # 1. Test all 6 representative record types: frame loading, timestamps, ROI, cache & release, UMN mask
    rep_queries = [
        ("HERMES_Bottleneck", "ao-240-400", "cam2", "throat_entry"),
        ("HERMES_Bottleneck", "ao-240-400", "cam2", "downstream_exit"),
        ("HERMES_Bottleneck", "ao-240-400", "cam1", "upstream_approach"),
        ("PETS-2009", "S2_L1", "View_001", "concourse_walkway"),
        ("UMN", "UMN_S2_Indoor", "cam_umn", "indoor_lobby"),
        ("UMN", "UMN_S3_Plaza", "cam_umn", "plaza_center"),
    ]
    rep_rows = []
    for ds, vid, cam, zone in rep_queries:
        sub = manifest_df[
            (manifest_df["dataset"] == ds)
            & (manifest_df["video_id"] == vid)
            & (manifest_df["camera_id"] == cam)
            & (manifest_df["zone_id"] == zone)
        ]
        assert len(sub) > 0, f"Missing representative record for {(ds, vid, cam, zone)}"
        # Pick a late-ish window for UMN Indoor so we also test abnormal frames where banner appears
        row = sub.iloc[-1].to_dict()
        rep_rows.append(row)

        roi = roi_defs["rois"][row["roi_ref"]]
        assert roi["image_width"] == int(row["image_width"])
        assert roi["image_height"] == int(row["image_height"])

        src = WindowFrameSource(row, max_cached_frames=8)
        assert src.num_frames == int(row["end_frame"]) - int(row["start_frame"])
        for local_idx in [0, src.num_frames // 2, src.num_frames - 1]:
            frame = src.get_frame(local_idx)
            assert frame.shape == (int(row["image_height"]), int(row["image_width"]), 3)
            t_s = src.frame_timestamp_s(local_idx)
            assert float(row["start_time_s"]) - 1e-6 <= t_s <= float(row["end_time_s"]) + 1e-6
            if ds == "UMN":
                # Mandatory y < 30 mask must be pure black (0) on every UMN frame
                assert np.all(frame[0:30, 0:320, :] == 0), f"UMN mask failed on {row['record_id']} idx={local_idx}"
        assert len(src._cache) <= 8
        src.release()
        assert src._cap is None and len(src._cache) == 0

    print("PASS [1/5]: All 6 representative record types loaded, bounded cache released, UMN y<30 masked.")

    # 2. Test validation rules, SQLite persistence, resume, revision history, and progress tracking
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_annotations.sqlite"
        export_dir = tmp / "exports"
        store = AnnotationStore(db_path)

        # Validation negative checks — verify each raises ValueError and writes nothing
        invalid_cases = [
            (rep_rows[0], "Risky", ["E_CRIT_CONGESTION"], "High", "", ""),
            (rep_rows[0], "Risky", ["E_STOP_GO_SHOCK"], "High", "", ""),
            (rep_rows[0], "Risky", ["E_CRIT_CONGESTION", "E_FALL_BLOCKAGE"], "High", "", ""),
            (rep_rows[1], "Normal", [], "High", "", ""),
            (rep_rows[1], "Moderate", [], "Medium", "", ""),
            (rep_rows[1], "Dense", [], "High", "", ""),
            (rep_rows[1], "Unassessable", [], "Low", "", ""),
            (rep_rows[2], "Abstain / Uncertain", ["E_HIGH_PACKING"], "Low", "ambiguous", ""),
        ]
        for row_arg, out_arg, ev_arg, conf_arg, rsn_arg, note_arg in invalid_cases:
            before_count = len(store.get_all_annotations())
            before_revs = len(store.get_revisions(row_arg["record_id"]))
            try:
                store.save_annotation(row_arg, out_arg, ev_arg, conf_arg, reason=rsn_arg, notes=note_arg)
                raise AssertionError(f"Expected ValueError for {(out_arg, ev_arg, rsn_arg, note_arg)}")
            except ValueError:
                pass
            assert len(store.get_all_annotations()) == before_count
            assert len(store.get_revisions(row_arg["record_id"])) == before_revs

        # Valid saves across all outcome categories
        store.save_annotation(
            rep_rows[0],
            "Risky",
            ["E_CRIT_CONGESTION", "E_FALL_BLOCKAGE"],
            "High",
            notes="Crowd was critically congested before fall occurred.",
        )
        store.save_annotation(rep_rows[1], "Moderate", ["E_MOD_PACKING"], "Medium")
        store.save_annotation(rep_rows[2], "Unassessable", [], "Low", reason="severe_occlusion")
        store.save_annotation(rep_rows[3], "Normal", ["E_LOW_PACKING", "E_FREE_FLOW"], "High")
        store.save_annotation(rep_rows[4], "Abstain / Uncertain", [], "Low", reason="mixed_roi_conflicting_cues")
        store.save_annotation(rep_rows[5], "Dense", ["E_HIGH_PACKING", "E_RESTRICTED_MOBILITY"], "High")

        # Edit existing annotation -> must create revision 2 without overwriting revision 1
        store.save_annotation(rep_rows[1], "Dense", ["E_HIGH_PACKING"], "High", notes="Corrected after review")
        revs = store.get_revisions(rep_rows[1]["record_id"])
        assert len(revs) == 2
        assert revs[0]["revision_number"] == 1 and revs[0]["label"] == "Moderate"
        assert revs[1]["revision_number"] == 2 and revs[1]["label"] == "Dense"

        # Simulate close & restart
        del store
        store2 = AnnotationStore(db_path)
        prog = store2.get_progress_counts(len(manifest_df))
        assert prog["total"] == 195
        assert prog["reviewed"] == 6
        assert prog["labelled"] == 4
        assert prog["unassessable"] == 1
        assert prog["abstained"] == 1
        assert prog["pending"] == 189

        abstained_rec = store2.get_annotation(rep_rows[4]["record_id"])
        assert abstained_rec is not None
        assert abstained_rec["abstained"] is True
        assert abstained_rec["label"] is None

        # Export CSV and JSONL and verify exact match
        csv_p, jsonl_p = store2.export_annotations(manifest_df, export_dir)
        csv_df = pd.read_csv(csv_p)
        with open(jsonl_p, "r", encoding="utf-8") as f:
            jsonl_recs = [json.loads(line) for line in f]
        assert len(csv_df) == 6 and len(jsonl_recs) == 6
        assert any(r["record_id"] == rep_rows[4]["record_id"] and r["label"] is None and r["abstained"] is True for r in jsonl_recs)

        print("PASS [2/5]: Validation rules, Risky/E_FALL_BLOCKAGE checks, SQLite persistence, revisions, and exports.")

        # 3. GUI smoke test (withdrawn root) across representative records
        root = tk.Tk()
        root.withdraw()
        app = PilotAnnotatorApp(
            root,
            manifest_csv=DEFAULT_MANIFEST_CSV,
            roi_json=DEFAULT_ROI_JSON,
            db_path=db_path,
            export_dir=export_dir,
        )
        for r in rep_rows:
            app._apply_filters(target_record_id=r["record_id"])
            app._step_frame(1)
            app.show_roi_var.set(False)
            app._render_frame()
            app.show_roi_var.set(True)
            app._render_frame()

        # Test combobox cancellation on unsaved changes (both filter change and record jump)
        active_id = rep_rows[0]["record_id"]
        other_id = rep_rows[1]["record_id"]
        app._apply_filters(target_record_id=active_id)
        app.outcome_var.set("Normal")
        app._on_outcome_selected()
        assert app.dirty is True

        with patch("pilot_annotator_app.messagebox.askyesno", return_value=False):
            app.f_dataset.set("PETS-2009")
            app._on_filter_change()
            assert app.f_dataset.get() == "All", "Filter combobox should revert on cancel"
            assert app.frame_source is not None and app.frame_source.record["record_id"] == active_id
            assert app.dirty is True and app.outcome_var.get() == "Normal"

            app.f_window.set(other_id)
            app._on_record_jump()
            assert app.f_window.get() == active_id, "Record combobox should revert on cancel"
            assert app.frame_source is not None and app.frame_source.record["record_id"] == active_id
            assert app.dirty is True and app.outcome_var.get() == "Normal"

        app.dirty = False
        app._release_source()
        root.destroy()
        print("PASS [3/5]: Tkinter GUI smoke test + combobox cancellation across representative records.")

    # 4. Verify Phase 1-5 file counts & manifest untouched
    a = sum(1 for _ in (ROOT_DIR / "runs/module_a/temporal_analysis/approach_a_cnn_lstm").rglob("*") if _.is_file())
    b = sum(1 for _ in (ROOT_DIR / "runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm").rglob("*") if _.is_file())
    q = sum(1 for _ in (ROOT_DIR / "runs/module_a/temporal_analysis/stage5_qualitative").rglob("*") if _.is_file())
    assert (a, b, q) == (95, 75, 12), f"Phase 1-5 changed: {(a, b, q)}"
    print("PASS [4/5]: Phase 1-5 outputs unchanged (95 / 75 / 12).")

    # 5. Confirm real annotation DB was NOT polluted by test run (0 rows if file exists)
    real_db = ROOT_DIR / "runs" / "module_a" / "phase6" / "pilot_annotations" / "pilot_annotations.sqlite"
    if real_db.exists():
        conn = sqlite3.connect(f"file:{real_db}?mode=ro", uri=True)
        try:
            ann_cnt = conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0]
            rev_cnt = conn.execute("SELECT COUNT(*) FROM annotation_revisions").fetchone()[0]
        finally:
            conn.close()
        assert ann_cnt == 0 and rev_cnt == 0, f"Real DB has non-zero rows: annotations={ann_cnt}, revisions={rev_cnt}"
    print("PASS [5/5]: Real pilot annotation store remains clean (0 annotation rows, 0 revision rows).")
    print("\nALL STAGE 5 TESTS PASSED.")


if __name__ == "__main__":
    run_tests()

