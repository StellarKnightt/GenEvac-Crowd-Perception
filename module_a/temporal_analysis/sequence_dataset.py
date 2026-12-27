"""
sequence_dataset.py — Stage 3A, Step 1
=======================================
GenEvac Module A | Phase 5: Temporal Crowd-Behaviour Analysis
Approach A: Pretrained Frozen CNN + LSTM

Purpose
-------
Build and verify 8-step sliding-window sequences from Stage 1 CNN features and
temporal features.  Generates two output artefacts:
  - sequence_manifest.csv   : one row per sequence (433 total)
  - split_manifest.json     : LOVO (3 folds) + LOSO (11 folds) split definitions

Design constraints
------------------
* Sequence length  : 8 consecutive 0.5-second windows (stride 1).
* Endpoint label   : weak_banner_label of the LAST window in the sequence.
  - This is a weak dataset reference annotation, NOT independent ground truth.
  - It is NEVER used as a model input feature.
* Warmup exclusion : sequences whose endpoint window_idx < 7 cannot exist by
  construction (a sequence of length 8 starting at window 0 always has endpoint
  window_idx 7).  No explicit warmup filter is therefore needed.
* CNN alignment    : CNN .npy arrays do NOT contain their own frame/timestamp
  metadata.  Alignment is established through the documented Stage 1 extraction
  order (chronological within each scenario) and verified programmatically by
  asserting that the .npy row count matches the per-scenario window count in
  umn_05s_features.csv and that (scenario_id, window_idx, start_frame,
  end_frame, start_seconds, end_seconds) are consistent between the features
  CSV, the markers CSV, and the implied CNN row index.
* No scenario boundary crossing : sequences are built independently per scenario.
* Overlapping sequences : adjacent stride-1 sequences share 7 of 8 steps.
  They are NOT treated as statistically independent observations in evaluation.
* LOVO folds  : train/val/test are disjoint at the camera-view level (test view
  never appears in train or val).
* LOSO folds  : train/val/test are disjoint at the scenario level.  Val scenario
  is always from the same camera view as the test scenario.

Terminology
-----------
  elevated_temporal_activity_candidate : sequence whose endpoint weak_banner_label == 1
  normal_baseline                      : sequence whose endpoint weak_banner_label == 0

Usage
-----
  python module_a/temporal_analysis/sequence_dataset.py

Outputs
-------
  runs/module_a/temporal_analysis/approach_a_cnn_lstm/sequence_manifest.csv
  runs/module_a/temporal_analysis/approach_a_cnn_lstm/split_manifest.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEAT_CSV     = os.path.join(PROJECT_ROOT, "runs", "module_a", "temporal_analysis", "umn_05s_features.csv")
MARKS_CSV    = os.path.join(PROJECT_ROOT, "runs", "module_a", "temporal_analysis", "umn_weak_reference_markers.csv")
CNN_DIR      = os.path.join(PROJECT_ROOT, "runs", "module_a", "temporal_analysis", "cnn_features")
OUT_DIR      = os.path.join(PROJECT_ROOT, "runs", "module_a", "temporal_analysis", "approach_a_cnn_lstm")
MANIFEST_CSV = os.path.join(OUT_DIR, "sequence_manifest.csv")
SPLIT_JSON   = os.path.join(OUT_DIR, "split_manifest.json")

SEQ_LEN = 8  # consecutive 0.5-second windows per sequence

# Camera-view assignment: scenario_id → view number
SCENARIO_VIEW: dict[int, int] = {
    1: 1, 2: 1,                        # View 1 — Lawn
    3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2,  # View 2 — Hallway
    9: 3, 10: 3, 11: 3,               # View 3 — Plaza
}

# Expected per-scenario sequence counts (window_count - SEQ_LEN + 1)
EXPECTED_SCENARIO_SEQ: dict[int, int] = {
    1: 34, 2: 48, 3: 29, 4: 38, 5: 44,
    6: 31, 7: 52, 8: 37, 9: 36, 10: 38, 11: 46,
}
EXPECTED_TOTAL_SEQS = 433
EXPECTED_TOTAL_POS  = 75
EXPECTED_TOTAL_NEG  = 358

# Per-view expected counts  {view: (pos, neg)}
EXPECTED_VIEW_COUNTS: dict[int, tuple[int, int]] = {
    1: (13, 69),
    2: (55, 176),
    3: (7, 113),
}

# ---------------------------------------------------------------------------
# LOVO fold definitions  (test view isolated; val from different scenario)
# ---------------------------------------------------------------------------
# Format: {fold_id: {test_sids, val_sids, train_sids}}
LOVO_FOLDS: dict[int, dict[str, list[int]]] = {
    1: {
        "test_sids":  [1, 2],           # View 1
        "val_sids":   [5],              # View 2 — 14 positive seqs
        "train_sids": [3, 4, 6, 7, 8, 9, 10, 11],
    },
    2: {
        "test_sids":  [3, 4, 5, 6, 7, 8],  # View 2
        "val_sids":   [1],              # View 1 — 6 positive seqs
        "train_sids": [2, 9, 10, 11],
    },
    3: {
        "test_sids":  [9, 10, 11],      # View 3
        "val_sids":   [5],              # View 2 — 14 positive seqs
        "train_sids": [1, 2, 3, 4, 6, 7, 8],
    },
}

# LOSO fold definitions — val scenario always from same view as test, cyclic
# Format: {test_sid: val_sid}
LOSO_VAL_MAP: dict[int, int] = {
    1: 2,   # View 1 pair
    2: 1,
    3: 4,   # View 2 cyclic
    4: 5,
    5: 6,
    6: 7,
    7: 8,
    8: 3,
    9: 10,  # View 3 cyclic
    10: 11,
    11: 9,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assert(condition: bool, message: str) -> None:
    """Raise AssertionError with message if condition is False."""
    if not condition:
        raise AssertionError(message)


def _sep(char: str = "-", width: int = 70) -> None:
    print(char * width)


def _header(title: str) -> None:
    _sep("=")
    print(f"  {title}")
    _sep("=")


# ---------------------------------------------------------------------------
# Step 1 — Load and validate input data
# ---------------------------------------------------------------------------

def load_and_validate() -> tuple[pd.DataFrame, pd.DataFrame, dict[int, np.ndarray]]:
    _header("STEP 1: Load and validate input data")

    # --- Feature CSV ---
    _assert(os.path.isfile(FEAT_CSV), f"Features CSV not found: {FEAT_CSV}")
    feat = pd.read_csv(FEAT_CSV)
    _assert(feat.shape[0] == 510, f"Expected 510 feature rows, got {feat.shape[0]}")
    _assert(feat.shape[1] == 19,  f"Expected 19 feature columns, got {feat.shape[1]}")
    _assert("weak_banner_label" not in feat.columns,
            "weak_banner_label must NOT appear in features CSV (separation violation)")
    print(f"[OK] umn_05s_features.csv: {feat.shape[0]} rows, {feat.shape[1]} columns")

    # --- Markers CSV ---
    _assert(os.path.isfile(MARKS_CSV), f"Markers CSV not found: {MARKS_CSV}")
    marks = pd.read_csv(MARKS_CSV)
    _assert(marks.shape[0] == 510, f"Expected 510 marker rows, got {marks.shape[0]}")
    _assert("weak_banner_label" in marks.columns,
            "weak_banner_label column missing from markers CSV")
    print(f"[OK] umn_weak_reference_markers.csv: {marks.shape[0]} rows")

    total_pos = int(marks["weak_banner_label"].sum())
    total_neg = 510 - total_pos
    print(f"     Window-level labels: {total_pos} positive, {total_neg} negative (all 510 windows)")

    # --- Row-level alignment: features ↔ markers ---
    for col in ["scenario_id", "window_idx", "start_frame", "end_frame",
                "start_seconds", "end_seconds"]:
        _assert(col in feat.columns,  f"Column '{col}' missing from features CSV")
        _assert(col in marks.columns, f"Column '{col}' missing from markers CSV")
        mismatch = (feat[col].values != marks[col].values).sum()
        _assert(mismatch == 0,
                f"Column '{col}': {mismatch} mismatches between features and markers CSVs")
    print("[OK] Row-level alignment: features ↔ markers (all 6 key columns match)")

    # --- CNN arrays ---
    cnn_arrays: dict[int, np.ndarray] = {}
    for s in range(1, 12):
        path = os.path.join(CNN_DIR, f"scenario_{s:02d}_cnn.npy")
        _assert(os.path.isfile(path), f"CNN array not found: {path}")
        arr = np.load(path)
        expected_rows = int((feat["scenario_id"] == s).sum())
        _assert(arr.ndim == 2,
                f"S{s:02d} CNN array must be 2-D, got shape {arr.shape}")
        _assert(arr.shape[0] == expected_rows,
                f"S{s:02d} CNN rows={arr.shape[0]}, expected {expected_rows}")
        _assert(arr.shape[1] == 512,
                f"S{s:02d} CNN dim={arr.shape[1]}, expected 512")
        _assert(arr.dtype == np.float32,
                f"S{s:02d} CNN dtype={arr.dtype}, expected float32")
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
        _assert(nan_count == 0, f"S{s:02d} CNN array contains {nan_count} NaN values")
        _assert(inf_count == 0, f"S{s:02d} CNN array contains {inf_count} Inf values")
        cnn_arrays[s] = arr

    print(f"[OK] CNN arrays: 11 scenarios loaded, all (N_s, 512) float32, NaN=0, Inf=0")

    # --- Per-scenario row continuity (window_idx must be 0,1,2,...,N_s-1) ---
    for s in range(1, 12):
        s_feat = feat[feat["scenario_id"] == s]["window_idx"].values
        expected_idx = np.arange(len(s_feat), dtype=s_feat.dtype)
        _assert(np.array_equal(s_feat, expected_idx),
                f"S{s:02d}: window_idx not sequential 0..{len(s_feat)-1}")
    print("[OK] Per-scenario window_idx is sequential 0..N_s-1 for all 11 scenarios")

    return feat, marks, cnn_arrays


# ---------------------------------------------------------------------------
# Step 2 — Build sequence manifest
# ---------------------------------------------------------------------------

def build_sequence_manifest(feat: pd.DataFrame,
                             marks: pd.DataFrame,
                             cnn_arrays: dict[int, np.ndarray]) -> pd.DataFrame:
    _header("STEP 2: Build sequence manifest")

    rows = []
    seq_id = 0

    for s in range(1, 12):
        s_feat  = feat[feat["scenario_id"] == s].reset_index(drop=True)
        s_marks = marks[marks["scenario_id"] == s].reset_index(drop=True)
        n_win   = len(s_feat)
        view    = SCENARIO_VIEW[s]
        n_seq   = n_win - SEQ_LEN + 1

        for i in range(n_seq):
            ep_idx = i + SEQ_LEN - 1          # endpoint window_idx (== ep_row in s_feat)

            # Context metadata
            ctx_start_win = int(s_feat.loc[i, "window_idx"])           # always == i
            ep_win        = int(s_feat.loc[ep_idx, "window_idx"])      # always == i+7

            # Verification: endpoint must equal context_start + 7
            _assert(ep_win == ctx_start_win + 7,
                    f"S{s:02d} seq {seq_id}: ep_win={ep_win} != ctx_start+7={ctx_start_win+7}")
            # Must never cross scenario boundary (guaranteed by construction but verify)
            _assert(ctx_start_win >= 0 and ep_win < n_win,
                    f"S{s:02d} seq {seq_id}: boundary violation idx [{ctx_start_win},{ep_win}]")

            start_frame   = int(s_feat.loc[i,      "start_frame"])
            end_frame     = int(s_feat.loc[ep_idx,  "end_frame"])
            start_seconds = float(s_feat.loc[i,     "start_seconds"])
            end_seconds   = float(s_feat.loc[ep_idx,"end_seconds"])
            label         = int(s_marks.loc[ep_idx, "weak_banner_label"])

            rows.append({
                "seq_id":                   seq_id,
                "scenario_id":              s,
                "camera_view":              view,
                "context_start_window_idx": ctx_start_win,
                "endpoint_window_idx":      ep_win,
                "start_frame":              start_frame,
                "end_frame":                end_frame,
                "start_seconds":            start_seconds,
                "end_seconds":              end_seconds,
                "weak_banner_label":        label,
            })
            seq_id += 1

    manifest = pd.DataFrame(rows)
    print(f"Built {len(manifest)} sequences across 11 scenarios")
    return manifest


# ---------------------------------------------------------------------------
# Step 3 — Verify sequence manifest
# ---------------------------------------------------------------------------

def verify_manifest(manifest: pd.DataFrame) -> None:
    _header("STEP 3: Verify sequence manifest")

    # --- Total count ---
    _assert(len(manifest) == EXPECTED_TOTAL_SEQS,
            f"Total sequences: expected {EXPECTED_TOTAL_SEQS}, got {len(manifest)}")
    print(f"[OK] Total sequences: {len(manifest)} (expected {EXPECTED_TOTAL_SEQS})")

    # --- Total class counts ---
    actual_pos = int(manifest["weak_banner_label"].sum())
    actual_neg = len(manifest) - actual_pos
    _assert(actual_pos == EXPECTED_TOTAL_POS,
            f"Total positive: expected {EXPECTED_TOTAL_POS}, got {actual_pos}")
    _assert(actual_neg == EXPECTED_TOTAL_NEG,
            f"Total negative: expected {EXPECTED_TOTAL_NEG}, got {actual_neg}")
    print(f"[OK] Class split: {actual_pos} positive ({100*actual_pos/len(manifest):.1f}%), "
          f"{actual_neg} negative")

    # --- Per-scenario sequence counts ---
    print("\nPer-scenario sequence counts:")
    print("%-6s %-6s %-6s %-6s %-6s %-26s %-26s" %
          ("Scen", "View", "Seqs", "Pos", "Neg",
           "First endpoint time (s)", "Last endpoint time (s)"))
    for s in range(1, 12):
        s_man = manifest[manifest["scenario_id"] == s]
        n     = len(s_man)
        pos   = int(s_man["weak_banner_label"].sum())
        neg   = n - pos
        v     = SCENARIO_VIEW[s]
        _assert(n == EXPECTED_SCENARIO_SEQ[s],
                f"S{s:02d}: expected {EXPECTED_SCENARIO_SEQ[s]} seqs, got {n}")
        first_t = float(s_man.iloc[0]["end_seconds"])
        last_t  = float(s_man.iloc[-1]["end_seconds"])
        print("S%02d    V%d     %-6d %-6d %-6d %-26.3f %-26.3f" %
              (s, v, n, pos, neg, first_t, last_t))

    print("\n[OK] All per-scenario sequence counts match expected values")

    # --- Per-view class counts ---
    print("\nPer-view class counts:")
    for v in [1, 2, 3]:
        v_man     = manifest[manifest["camera_view"] == v]
        pos       = int(v_man["weak_banner_label"].sum())
        neg       = len(v_man) - pos
        exp_pos, exp_neg = EXPECTED_VIEW_COUNTS[v]
        _assert(pos == exp_pos,
                f"View{v}: expected {exp_pos} positive, got {pos}")
        _assert(neg == exp_neg,
                f"View{v}: expected {exp_neg} negative, got {neg}")
        print("  View%d: pos=%d, neg=%d, total=%d [OK]" % (v, pos, neg, pos+neg))

    # --- No scenario boundary crossing ---
    for _, row in manifest.iterrows():
        _assert(row["endpoint_window_idx"] == row["context_start_window_idx"] + 7,
                "Sequence span is not exactly 7 windows from context_start to endpoint")
    print("\n[OK] All sequences span exactly 8 windows (endpoint = start + 7)")

    # --- All endpoint window indices >= 7 (warmup endpoints impossible by construction) ---
    min_ep = int(manifest["endpoint_window_idx"].min())
    _assert(min_ep == 7, f"Minimum endpoint window_idx should be 7, got {min_ep}")
    print(f"[OK] Minimum endpoint window_idx = {min_ep} (all sequences have >= 8 windows of history)")

    # --- seq_id is unique and contiguous ---
    _assert(manifest["seq_id"].nunique() == len(manifest),
            "seq_id values are not unique")
    _assert(sorted(manifest["seq_id"].tolist()) == list(range(len(manifest))),
            "seq_id values are not 0-based contiguous")
    print("[OK] seq_id: unique and 0-based contiguous")


# ---------------------------------------------------------------------------
# Step 4 — Generate LOVO split manifest
# ---------------------------------------------------------------------------

def build_lovo_splits(manifest: pd.DataFrame) -> dict:
    _header("STEP 4: Generate LOVO split manifest")

    lovo_output = {}

    for fold_id, fold_def in LOVO_FOLDS.items():
        test_sids  = fold_def["test_sids"]
        val_sids   = fold_def["val_sids"]
        train_sids = fold_def["train_sids"]

        # Verify disjoint scenario sets
        all_sids = set(test_sids) | set(val_sids) | set(train_sids)
        _assert(all_sids == set(range(1, 12)),
                f"LOVO fold {fold_id}: scenario IDs do not cover all 11 scenarios: {all_sids}")
        _assert(len(set(test_sids) & set(val_sids))   == 0,
                f"LOVO fold {fold_id}: test/val overlap in scenario IDs")
        _assert(len(set(test_sids) & set(train_sids)) == 0,
                f"LOVO fold {fold_id}: test/train overlap in scenario IDs")
        _assert(len(set(val_sids)  & set(train_sids)) == 0,
                f"LOVO fold {fold_id}: val/train overlap in scenario IDs")

        # Verify test-view isolation (no test-view scenarios in train or val)
        test_views  = set(SCENARIO_VIEW[s] for s in test_sids)
        val_views   = set(SCENARIO_VIEW[s] for s in val_sids)
        train_views = set(SCENARIO_VIEW[s] for s in train_sids)
        _assert(len(test_views & val_views)   == 0,
                f"LOVO fold {fold_id}: test camera view appears in val set")
        _assert(len(test_views & train_views) == 0,
                f"LOVO fold {fold_id}: test camera view appears in train set")

        # Assign sequences
        def _get_seq_ids(sids: list[int]) -> list[int]:
            return manifest[manifest["scenario_id"].isin(sids)]["seq_id"].tolist()

        train_ids = _get_seq_ids(train_sids)
        val_ids   = _get_seq_ids(val_sids)
        test_ids  = _get_seq_ids(test_sids)

        # Verify no seq_id overlap
        _assert(len(set(train_ids) & set(val_ids))   == 0,
                f"LOVO fold {fold_id}: train/val seq_id overlap")
        _assert(len(set(train_ids) & set(test_ids))  == 0,
                f"LOVO fold {fold_id}: train/test seq_id overlap")
        _assert(len(set(val_ids)   & set(test_ids))  == 0,
                f"LOVO fold {fold_id}: val/test seq_id overlap")
        _assert(len(train_ids) + len(val_ids) + len(test_ids) == EXPECTED_TOTAL_SEQS,
                f"LOVO fold {fold_id}: split seq count {len(train_ids)+len(val_ids)+len(test_ids)} != 433")

        def _counts(ids: list[int]) -> dict:
            sub = manifest[manifest["seq_id"].isin(ids)]
            pos = int(sub["weak_banner_label"].sum())
            return {"n": len(ids), "positive": pos, "negative": len(ids) - pos}

        lovo_output[f"fold_{fold_id}"] = {
            "test_scenarios":  test_sids,
            "test_views":      sorted(test_views),
            "val_scenarios":   val_sids,
            "train_scenarios": train_sids,
            "train":           {**_counts(train_ids), "seq_ids": train_ids},
            "val":             {**_counts(val_ids),   "seq_ids": val_ids},
            "test":            {**_counts(test_ids),  "seq_ids": test_ids},
        }

        print(f"LOVO Fold {fold_id}: "
              f"test=V{sorted(test_views)} (S{test_sids}), "
              f"val=S{val_sids}, "
              f"train={len(train_ids)} | val={len(val_ids)} | test={len(test_ids)}")
        print(f"           train pos={_counts(train_ids)['positive']}, "
              f"val pos={_counts(val_ids)['positive']}, "
              f"test pos={_counts(test_ids)['positive']}")

    print("[OK] All 3 LOVO folds pass: disjoint scenarios, isolated test views, full coverage")
    return lovo_output


# ---------------------------------------------------------------------------
# Step 5 — Generate LOSO split manifest
# ---------------------------------------------------------------------------

def build_loso_splits(manifest: pd.DataFrame) -> dict:
    _header("STEP 5: Generate LOSO split manifest")

    loso_output = {}

    for test_sid in range(1, 12):
        val_sid    = LOSO_VAL_MAP[test_sid]
        train_sids = [s for s in range(1, 12) if s not in (test_sid, val_sid)]

        # Verify same-view val selection
        _assert(SCENARIO_VIEW[val_sid] == SCENARIO_VIEW[test_sid],
                f"LOSO S{test_sid}: val S{val_sid} is view {SCENARIO_VIEW[val_sid]}, "
                f"but test is view {SCENARIO_VIEW[test_sid]}")
        # Verify disjoint
        _assert(val_sid not in train_sids,
                f"LOSO S{test_sid}: val scenario appears in train")
        _assert(test_sid not in train_sids,
                f"LOSO S{test_sid}: test scenario appears in train")
        all_sids = set([test_sid, val_sid] + train_sids)
        _assert(all_sids == set(range(1, 12)),
                f"LOSO S{test_sid}: scenario ID coverage incomplete")

        def _get_seq_ids(sids: list[int]) -> list[int]:
            return manifest[manifest["scenario_id"].isin(sids)]["seq_id"].tolist()

        train_ids = _get_seq_ids(train_sids)
        val_ids   = _get_seq_ids([val_sid])
        test_ids  = _get_seq_ids([test_sid])

        # No overlap
        _assert(len(set(train_ids) & set(val_ids))  == 0,
                f"LOSO S{test_sid}: train/val seq_id overlap")
        _assert(len(set(train_ids) & set(test_ids)) == 0,
                f"LOSO S{test_sid}: train/test seq_id overlap")
        _assert(len(set(val_ids)   & set(test_ids)) == 0,
                f"LOSO S{test_sid}: val/test seq_id overlap")
        _assert(len(train_ids) + len(val_ids) + len(test_ids) == EXPECTED_TOTAL_SEQS,
                f"LOSO S{test_sid}: split count {len(train_ids)+len(val_ids)+len(test_ids)} != 433")

        def _counts(ids: list[int]) -> dict:
            sub = manifest[manifest["seq_id"].isin(ids)]
            pos = int(sub["weak_banner_label"].sum())
            return {"n": len(ids), "positive": pos, "negative": len(ids) - pos}

        tc, vc, trc = _counts(test_ids), _counts(val_ids), _counts(train_ids)

        loso_output[f"scenario_{test_sid:02d}"] = {
            "test_scenario":   test_sid,
            "test_view":       SCENARIO_VIEW[test_sid],
            "val_scenario":    val_sid,
            "val_view":        SCENARIO_VIEW[val_sid],
            "train_scenarios": train_sids,
            "train":           {**trc, "seq_ids": train_ids},
            "val":             {**vc,  "seq_ids": val_ids},
            "test":            {**tc,  "seq_ids": test_ids},
        }

        print(f"LOSO S{test_sid:02d} (V{SCENARIO_VIEW[test_sid]}): "
              f"val=S{val_sid}, "
              f"train={trc['n']} (pos={trc['positive']}) | "
              f"val={vc['n']} (pos={vc['positive']}) | "
              f"test={tc['n']} (pos={tc['positive']})")

    print("[OK] All 11 LOSO folds pass: disjoint scenarios, same-view val, full coverage")
    return loso_output


# ---------------------------------------------------------------------------
# Step 6 — Save outputs
# ---------------------------------------------------------------------------

def save_outputs(manifest: pd.DataFrame, split_manifest: dict) -> None:
    _header("STEP 6: Save outputs")

    os.makedirs(OUT_DIR, exist_ok=True)

    # Sequence manifest CSV
    manifest.to_csv(MANIFEST_CSV, index=False)
    print(f"[OK] Saved sequence manifest: {MANIFEST_CSV}")
    print(f"     Rows={len(manifest)}, Columns={list(manifest.columns)}")

    # Split manifest JSON
    with open(SPLIT_JSON, "w") as f:
        json.dump(split_manifest, f, indent=2)
    print(f"[OK] Saved split manifest:    {SPLIT_JSON}")


# ---------------------------------------------------------------------------
# Step 7 — Final summary report
# ---------------------------------------------------------------------------

def print_final_report(manifest: pd.DataFrame, split_manifest: dict) -> None:
    _header("STEP 7: Final verification summary")

    print("SEQUENCE MANIFEST SUMMARY")
    print(f"  Total sequences    : {len(manifest)}")
    pos = int(manifest["weak_banner_label"].sum())
    neg = len(manifest) - pos
    print(f"  Positive (banner=1): {pos}  ({100*pos/len(manifest):.1f}%)  — elevated_temporal_activity_candidate")
    print(f"  Negative (banner=0): {neg}  ({100*neg/len(manifest):.1f}%)  — normal_baseline")
    print(f"  Sequence length    : {SEQ_LEN} consecutive 0.5-second windows")
    print(f"  Stride             : 1 (adjacent sequences overlap by {SEQ_LEN-1} steps)")
    print(f"  Endpoint label     : weak_banner_label of window_idx = context_start + 7")
    print()

    print("ALIGNMENT NOTES")
    print("  CNN .npy arrays do NOT contain frame/timestamp metadata.")
    print("  Alignment is established through:")
    print("    (1) Documented Stage 1 extraction order (chronological within scenario)")
    print("    (2) Matching row count: CNN shape[0] == per-scenario window count in features CSV")
    print("    (3) Verified consistency of (scenario_id, window_idx, start_frame, end_frame)")
    print("        between features CSV, markers CSV, and implied CNN row index")
    print()

    print("WEAK REFERENCE LABEL DOCUMENTATION")
    print("  weak_banner_label is derived from UMN's baked-in 'Abnormal Crowd Activity' banner.")
    print("  It is a weak dataset reference annotation with known timing inaccuracies.")
    print("  It is NOT independent ground truth, NOT a stampede/panic/evacuation label.")
    print("  It is NEVER used as a model input feature.")
    print("  It is ONLY used as the supervised endpoint label for CNN+LSTM training/evaluation.")
    print()

    print("LOVO SPLIT SUMMARY (3 folds)")
    for k, v in split_manifest["lovo"].items():
        print(f"  {k}: test=V{v['test_views']} S{v['test_scenarios']} | "
              f"val=S{v['val_scenarios']} | "
              f"train={v['train']['n']} (pos={v['train']['positive']}) | "
              f"val={v['val']['n']} (pos={v['val']['positive']}) | "
              f"test={v['test']['n']} (pos={v['test']['positive']})")
    print()

    print("LOSO SPLIT SUMMARY (11 folds)")
    for k, v in split_manifest["loso"].items():
        print(f"  {k}: test S{v['test_scenario']:02d}(V{v['test_view']}) | "
              f"val S{v['val_scenario']:02d}(V{v['val_view']}) | "
              f"train={v['train']['n']} (pos={v['train']['positive']}) | "
              f"val={v['val']['n']} (pos={v['val']['positive']}) | "
              f"test={v['test']['n']} (pos={v['test']['positive']})")
    print()

    _sep("=")
    print("  ALL ASSERTIONS PASSED — sequence_dataset.py completed successfully")
    _sep("=")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print()
    _sep("*")
    print("  GenEvac Module A | Phase 5 Stage 3A Step 1 — sequence_dataset.py")
    _sep("*")
    print()

    try:
        # Step 1: load & validate
        feat, marks, cnn_arrays = load_and_validate()

        # Step 2: build manifest
        manifest = build_sequence_manifest(feat, marks, cnn_arrays)

        # Step 3: verify manifest
        verify_manifest(manifest)

        # Step 4: LOVO splits
        lovo_splits = build_lovo_splits(manifest)

        # Step 5: LOSO splits
        loso_splits = build_loso_splits(manifest)

        # Assemble split manifest
        split_manifest = {"lovo": lovo_splits, "loso": loso_splits}

        # Step 6: save
        save_outputs(manifest, split_manifest)

        # Step 7: final report
        print_final_report(manifest, split_manifest)

    except AssertionError as e:
        print()
        print("[ASSERTION FAILED]", e, file=sys.stderr)
        return 1
    except Exception as e:
        print()
        print("[ERROR]", type(e).__name__, e, file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

