"""Single-annotator Tkinter application for GenEvac Phase 6.3.2 pilot dataset."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from annotator_backend import (
    ABSTENTION_REASONS,
    CONFIDENCE_LEVELS,
    DEFAULT_DB_PATH,
    DEFAULT_EXPORT_DIR,
    DEFAULT_MANIFEST_CSV,
    DEFAULT_ROI_JSON,
    EVIDENCE_BY_CLASS,
    OUTCOME_OPTIONS,
    UNASSESSABLE_REASONS,
    AnnotationStore,
    WindowFrameSource,
    load_pilot_manifest,
    load_roi_definitions,
)

CRITERIA_HELP_TEXT = """GenEvac Phase 6.3.1 / 6.3.2 — Approved Annotation Criteria

1. ASSESSABLE RISK LABELS
• Normal:
  - Low crowding, stable movement, freedom of movement, no significant restriction.
  - Evidence: E_LOW_PACKING, E_FREE_FLOW

• Moderate:
  - Increasing crowding or minor movement restriction; generally stable flow; orderly queues or clustering may be present.
  - Evidence: E_MOD_PACKING, E_ORDINARY_QUEUE

• Dense:
  - High crowding and restricted movement; reduced individual mobility and limited free space.
  - A smoothly moving dense crowd remains Dense, NOT Risky.
  - Evidence: E_HIGH_PACKING, E_RESTRICTED_MOBILITY

• Risky (MANDATORY DUAL-CONDITION RULE):
  Requires BOTH:
  (1) Independently established critical congestion (E_CRIT_CONGESTION), AND
  (2) At least one independent dangerous/unstable movement indicator:
      - E_STOP_GO_SHOCK (compression/surging waves)
      - E_CRUSH_PUSH (crowd-level lateral swaying/compression destabilizing posture)
      - E_CONFLICT_TURBULENCE (chaotic multi-directional jostling/collisions in packed crowd)
      - E_FALL_BLOCKAGE (fall/collapse/pile-up in already critically congested crowd)

  Persistence & Guardrails:
  - Sustained instability should normally be visible for >= 50% of the 5s window (2.5s).
  - Exception (E_FALL_BLOCKAGE): An acute fall/collapse/blockage may qualify if the crowd was ALREADY critically congested immediately before the incident (explicit note required).
  - Ordinary counterflow, isolated jogging, a single motion spike, or visible pushing alone do NOT automatically qualify as Risky.

2. SEPARATE NON-RISK OUTCOMES
• Unassessable: Insufficient visual/technical evidence (severe occlusion, blur, low light, corrupted frames, insufficient visible duration). Reason required.
• Abstain / Uncertain: Footage is visible, but the risk class is genuinely ambiguous. Reason required.

3. MIXED EVIDENCE IN ROI
• Assign the highest clearly supported risk class within the target ROI (do not average conditions).
• If the highest plausible severity remains ambiguous, use Abstain / Uncertain.
"""

DISPLAY_W = 640
DISPLAY_H = 480


class PilotAnnotatorApp:
    """Local single-annotator GUI."""

    def __init__(
        self,
        root: tk.Tk,
        manifest_csv: Path = DEFAULT_MANIFEST_CSV,
        roi_json: Path = DEFAULT_ROI_JSON,
        db_path: Path = DEFAULT_DB_PATH,
        export_dir: Path = DEFAULT_EXPORT_DIR,
    ) -> None:
        self.root = root
        self.root.title("GenEvac Phase 6.3.2 — Pilot Risk Annotator (Single Annotator)")
        self.root.geometry("1260x820")
        self.root.minsize(1100, 740)

        self.manifest_df = load_pilot_manifest(manifest_csv)
        self.roi_defs = load_roi_definitions(roi_json)
        self.store = AnnotationStore(db_path)
        self.export_dir = export_dir

        self.filtered_indices: list[int] = list(range(len(self.manifest_df)))
        self.current_pos: int = 0
        self.frame_source: WindowFrameSource | None = None
        self.current_local_idx: int = 0
        self.is_playing: bool = False
        self.after_id: str | None = None
        self.photo_ref: ImageTk.PhotoImage | None = None
        self.dirty: bool = False
        self._loading_form: bool = False
        self._committed_filters: dict[str, str] = {
            "dataset": "All",
            "segment": "All",
            "camera": "All",
            "zone": "All",
            "status": "All",
        }
        self._committed_record: str = ""

        self._build_ui()
        self._refresh_progress()
        self._apply_filters(reset_to_first=True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        # Top progress + toolbar
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill=tk.X)

        self.progress_var = tk.StringVar(value="Progress: loading...")
        ttk.Label(top, textvariable=self.progress_var, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

        btn_bar = ttk.Frame(top)
        btn_bar.pack(side=tk.RIGHT)
        ttk.Button(btn_bar, text="Resume Pending", command=self._resume_pending).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_bar, text="Review Saved", command=self._open_review_window).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_bar, text="Criteria Help", command=self._open_help_window).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_bar, text="Export CSV / JSONL", command=self._export_data).pack(side=tk.LEFT, padx=3)

        # Filter bar
        flt = ttk.LabelFrame(self.root, text="Dataset Navigation & Filters", padding=6)
        flt.pack(fill=tk.X, padx=6, pady=(0, 4))

        self.f_dataset = tk.StringVar(value="All")
        self.f_segment = tk.StringVar(value="All")
        self.f_camera = tk.StringVar(value="All")
        self.f_zone = tk.StringVar(value="All")
        self.f_status = tk.StringVar(value="All")
        self.f_window = tk.StringVar(value="")

        datasets = ["All"] + sorted(self.manifest_df["dataset"].unique().tolist())
        segments = ["All"] + sorted(self.manifest_df["manifest_id"].unique().tolist())
        cameras = ["All"] + sorted(self.manifest_df["camera_id"].unique().tolist())
        zones = ["All"] + sorted(self.manifest_df["zone_id"].unique().tolist())
        statuses = ["All", "Pending", "Labelled", "Unassessable", "Abstained"]

        for lbl, var, vals, w in [
            ("Dataset:", self.f_dataset, datasets, 16),
            ("Segment:", self.f_segment, segments, 17),
            ("Camera:", self.f_camera, cameras, 10),
            ("Zone:", self.f_zone, zones, 17),
            ("Status:", self.f_status, statuses, 12),
        ]:
            ttk.Label(flt, text=lbl).pack(side=tk.LEFT, padx=(4, 2))
            cb = ttk.Combobox(flt, textvariable=var, values=vals, state="readonly", width=w)
            cb.pack(side=tk.LEFT, padx=(0, 6))
            cb.bind("<<ComboboxSelected>>", lambda _e: self._on_filter_change())

        ttk.Label(flt, text="Record:").pack(side=tk.LEFT, padx=(4, 2))
        self.cb_record = ttk.Combobox(flt, textvariable=self.f_window, state="readonly", width=30)
        self.cb_record.pack(side=tk.LEFT, padx=(0, 6))
        self.cb_record.bind("<<ComboboxSelected>>", lambda _e: self._on_record_jump())

        ttk.Button(flt, text="◀ Prev", command=self._prev_record).pack(side=tk.LEFT, padx=2)
        ttk.Button(flt, text="Next ▶", command=self._next_record).pack(side=tk.LEFT, padx=2)

        # Main split area
        main = ttk.Frame(self.root, padding=6)
        main.pack(fill=tk.BOTH, expand=True)

        # Left pane: Video + playback controls
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        self.info_var = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.info_var, font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)

        self.pets_warn_var = tk.StringVar(value="")
        self.pets_warn_lbl = tk.Label(
            left,
            textvariable=self.pets_warn_var,
            fg="#8a4b00",
            bg="#fff3cd",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=6,
            pady=2,
        )

        self.canvas = tk.Canvas(left, width=DISPLAY_W, height=DISPLAY_H, bg="black", highlightthickness=1)
        self.canvas.pack(pady=4)

        self.time_var = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.time_var, font=("Consolas", 9)).pack(anchor=tk.W)

        self.scrubber_var = tk.IntVar(value=0)
        self.scrubber = ttk.Scale(
            left, from_=0, to=1, orient=tk.HORIZONTAL, variable=self.scrubber_var, command=self._on_scrub
        )
        self.scrubber.pack(fill=tk.X, pady=2)

        ctrl = ttk.Frame(left)
        ctrl.pack(fill=tk.X, pady=4)
        self.btn_play = ttk.Button(ctrl, text="Play", width=8, command=self._toggle_play)
        self.btn_play.pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="◀ Frame", command=lambda: self._step_frame(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Frame ▶", command=lambda: self._step_frame(1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Reset Start", command=lambda: self._seek_frame(0)).pack(side=tk.LEFT, padx=2)

        self.repeat_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Repeat Window", variable=self.repeat_var).pack(side=tk.LEFT, padx=8)

        self.show_roi_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Show ROI Overlay", variable=self.show_roi_var, command=self._render_frame).pack(
            side=tk.LEFT, padx=6
        )

        ttk.Label(ctrl, text="Speed:").pack(side=tk.LEFT, padx=(8, 2))
        self.speed_var = tk.StringVar(value="1.0x")
        ttk.Combobox(
            ctrl,
            textvariable=self.speed_var,
            values=["0.25x", "0.5x", "1.0x", "1.5x", "2.0x"],
            state="readonly",
            width=6,
        ).pack(side=tk.LEFT)

        # Right pane: Annotation form
        right = ttk.LabelFrame(main, text="Annotation Form (Single Annotator)", padding=10, width=420)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        self.rec_status_var = tk.StringVar(value="Status: Pending")
        ttk.Label(right, textvariable=self.rec_status_var, font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(0, 6))

        ttk.Label(right, text="1. Outcome (Risk Level or Separate Non-Risk Outcome):", font=("Segoe UI", 9, "bold")).pack(
            anchor=tk.W
        )
        self.outcome_var = tk.StringVar(value="")
        out_frame = ttk.Frame(right)
        out_frame.pack(fill=tk.X, pady=(2, 8))
        for i, opt in enumerate(OUTCOME_OPTIONS):
            rb = ttk.Radiobutton(
                out_frame,
                text=opt,
                value=opt,
                variable=self.outcome_var,
                command=self._on_outcome_selected,
            )
            rb.grid(row=i // 2, column=i % 2, sticky="w", padx=4, pady=2)

        ttk.Label(right, text="2. Observable Evidence Codes (manual selection):", font=("Segoe UI", 9, "bold")).pack(
            anchor=tk.W
        )
        self.ev_frame = ttk.Frame(right)
        self.ev_frame.pack(fill=tk.X, pady=(2, 8))
        self.ev_vars: dict[str, tk.BooleanVar] = {}
        self.ev_hint_var = tk.StringVar(value="Select an outcome above.")
        ttk.Label(right, textvariable=self.ev_hint_var, foreground="#555555", wraplength=390).pack(
            anchor=tk.W, pady=(0, 6)
        )

        ttk.Label(right, text="3. Confidence:", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)
        self.conf_var = tk.StringVar(value="High")
        conf_frame = ttk.Frame(right)
        conf_frame.pack(fill=tk.X, pady=(2, 8))
        for c in CONFIDENCE_LEVELS:
            ttk.Radiobutton(
                conf_frame, text=c, value=c, variable=self.conf_var, command=self._mark_dirty
            ).pack(side=tk.LEFT, padx=8)

        ttk.Label(
            right,
            text="4. Reason (required for Unassessable or Abstain / Uncertain):",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W)
        self.reason_var = tk.StringVar(value="")
        self.cb_reason = ttk.Combobox(right, textvariable=self.reason_var, values=[], width=45)
        self.cb_reason.pack(fill=tk.X, pady=(2, 8))
        self.cb_reason.bind("<<ComboboxSelected>>", lambda _e: self._mark_dirty())
        self.cb_reason.bind("<KeyRelease>", lambda _e: self._mark_dirty())

        ttk.Label(
            right,
            text="5. Notes (required if E_FALL_BLOCKAGE is selected):",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W)
        self.notes_txt = tk.Text(right, height=5, width=45, wrap=tk.WORD)
        self.notes_txt.pack(fill=tk.X, pady=(2, 10))
        self.notes_txt.bind("<KeyRelease>", lambda _e: self._mark_dirty())

        save_bar = ttk.Frame(right)
        save_bar.pack(fill=tk.X, pady=4)
        ttk.Button(save_bar, text="Save Annotation", command=self._save_current).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(save_bar, text="Save & Next ▶", command=self._save_and_next).pack(side=tk.LEFT, fill=tk.X, expand=True)

    # ── Filtering & Navigation ───────────────────────────────────────────────

    def _record_category(self, record_id: str, saved_map: dict[str, dict[str, Any]]) -> str:
        ann = saved_map.get(record_id)
        if ann is None:
            return "Pending"
        ot = ann["outcome_type"]
        if ot == "risk_label":
            return "Labelled"
        if ot == "unassessable":
            return "Unassessable"
        return "Abstained"

    def _apply_filters(self, reset_to_first: bool = False, target_record_id: str | None = None) -> None:
        saved_map = self.store.get_all_annotations()
        df = self.manifest_df
        idxs: list[int] = []
        for idx, row in df.iterrows():
            if self.f_dataset.get() != "All" and row["dataset"] != self.f_dataset.get():
                continue
            if self.f_segment.get() != "All" and row["manifest_id"] != self.f_segment.get():
                continue
            if self.f_camera.get() != "All" and row["camera_id"] != self.f_camera.get():
                continue
            if self.f_zone.get() != "All" and row["zone_id"] != self.f_zone.get():
                continue
            cat = self._record_category(str(row["record_id"]), saved_map)
            if self.f_status.get() != "All" and cat != self.f_status.get():
                continue
            idxs.append(int(idx))

        self.filtered_indices = idxs
        rec_labels = [str(df.loc[i, "record_id"]) for i in idxs]
        self.cb_record["values"] = rec_labels
        self._committed_filters = {
            "dataset": self.f_dataset.get(),
            "segment": self.f_segment.get(),
            "camera": self.f_camera.get(),
            "zone": self.f_zone.get(),
            "status": self.f_status.get(),
        }

        if not idxs:
            self._release_source()
            self.canvas.delete("all")
            self.info_var.set("No records match the selected filters.")
            self.f_window.set("")
            self._committed_record = ""
            return

        if target_record_id and target_record_id in rec_labels:
            self.current_pos = rec_labels.index(target_record_id)
        elif reset_to_first or self.current_pos >= len(idxs):
            self.current_pos = 0

        self._load_current_record()

    def _on_filter_change(self) -> None:
        if not self._confirm_discard_if_dirty():
            self.f_dataset.set(self._committed_filters["dataset"])
            self.f_segment.set(self._committed_filters["segment"])
            self.f_camera.set(self._committed_filters["camera"])
            self.f_zone.set(self._committed_filters["zone"])
            self.f_status.set(self._committed_filters["status"])
            return
        self._apply_filters(reset_to_first=True)

    def _on_record_jump(self) -> None:
        if not self._confirm_discard_if_dirty():
            self.f_window.set(self._committed_record)
            return
        target = self.f_window.get()
        rec_labels = list(self.cb_record["values"])
        if target in rec_labels:
            self.current_pos = rec_labels.index(target)
            self._load_current_record()

    def _prev_record(self) -> None:
        if not self.filtered_indices or self.current_pos <= 0:
            return
        if not self._confirm_discard_if_dirty():
            return
        self.current_pos -= 1
        self._load_current_record()

    def _next_record(self) -> None:
        if not self.filtered_indices or self.current_pos >= len(self.filtered_indices) - 1:
            return
        if not self._confirm_discard_if_dirty():
            return
        self.current_pos += 1
        self._load_current_record()

    def _resume_pending(self) -> None:
        if not self._confirm_discard_if_dirty():
            return
        saved_map = self.store.get_all_annotations()
        for pos, idx in enumerate(self.filtered_indices):
            rid = str(self.manifest_df.loc[idx, "record_id"])
            if rid not in saved_map:
                self.current_pos = pos
                self._load_current_record()
                return
        # If none pending in current filter, reset filters to All and jump to first pending
        self.f_dataset.set("All")
        self.f_segment.set("All")
        self.f_camera.set("All")
        self.f_zone.set("All")
        self.f_status.set("Pending")
        self._apply_filters(reset_to_first=True)

    # ── Record Loading & Playback ────────────────────────────────────────────

    def _release_source(self) -> None:
        self._stop_playback()
        if self.frame_source is not None:
            self.frame_source.release()
            self.frame_source = None

    def _load_current_record(self) -> None:
        self._release_source()
        if not self.filtered_indices:
            return

        row = self.manifest_df.loc[self.filtered_indices[self.current_pos]].to_dict()
        self._committed_record = str(row["record_id"])
        self.f_window.set(self._committed_record)
        self.frame_source = WindowFrameSource(row, max_cached_frames=32)
        self.current_local_idx = 0

        self.info_var.set(
            f"{row['record_id']}  |  {row['dataset']} / {row['video_id']} / {row['camera_id']} / Zone: {row['zone_id']}"
        )
        if row["dataset"] == "PETS-2009":
            self.pets_warn_var.set(
                "WARNING: PETS-2009 uses an approximate 7.0 FPS nominal timebase (source XML has no frame timestamps)."
            )
            self.pets_warn_lbl.pack(fill=tk.X, pady=(2, 2), before=self.canvas)
        else:
            self.pets_warn_lbl.pack_forget()

        self.scrubber.configure(to=max(1, self.frame_source.num_frames - 1))
        self.scrubber_var.set(0)
        self._populate_form_for_record(str(row["record_id"]))
        self._render_frame()

    def _render_frame(self) -> None:
        if self.frame_source is None:
            return
        rgb = self.frame_source.get_frame(self.current_local_idx)
        row = self.frame_source.record
        img = Image.fromarray(rgb)
        src_w, src_h = img.size

        # Scale preserving aspect ratio into DISPLAY_W x DISPLAY_H
        scale = min(DISPLAY_W / src_w, DISPLAY_H / src_h)
        disp_w, disp_h = int(round(src_w * scale)), int(round(src_h * scale))
        img = img.resize((disp_w, disp_h), Image.Resampling.BILINEAR)

        if self.show_roi_var.get():
            roi_info = self.roi_defs["rois"][str(row["roi_ref"])]
            pts = [(x * scale, y * scale) for x, y in roi_info["polygon_px"]]
            draw = ImageDraw.Draw(img, "RGBA")
            draw.polygon(pts, fill=(0, 255, 0, 38), outline=(0, 255, 0, 255), width=2)

        self.photo_ref = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(DISPLAY_W // 2, DISPLAY_H // 2, image=self.photo_ref, anchor=tk.CENTER)

        abs_f = self.frame_source.start_frame + self.current_local_idx
        t_cur = self.frame_source.frame_timestamp_s(self.current_local_idx)
        self.time_var.set(
            f"t = {t_cur:.2f}s  |  Window: [{row['start_time_s']:.2f}s, {row['end_time_s']:.2f}s)  |  "
            f"Frame {abs_f} in [{row['start_frame']}, {row['end_frame']})  ({self.current_local_idx + 1}/{self.frame_source.num_frames})"
        )

    def _toggle_play(self) -> None:
        if self.frame_source is None:
            return
        if self.is_playing:
            self._stop_playback()
        else:
            self.is_playing = True
            self.btn_play.configure(text="Pause")
            self._schedule_next_frame()

    def _stop_playback(self) -> None:
        self.is_playing = False
        self.btn_play.configure(text="Play")
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def _schedule_next_frame(self) -> None:
        if not self.is_playing or self.frame_source is None:
            return
        nxt = self.current_local_idx + 1
        if nxt >= self.frame_source.num_frames:
            if self.repeat_var.get():
                nxt = 0
            else:
                self._stop_playback()
                return
        self.current_local_idx = nxt
        self.scrubber_var.set(nxt)
        self._render_frame()

        speed = float(self.speed_var.get().replace("x", ""))
        delay_ms = max(10, int(round(1000.0 / (self.frame_source.fps * speed))))
        self.after_id = self.root.after(delay_ms, self._schedule_next_frame)

    def _step_frame(self, delta: int) -> None:
        if self.frame_source is None:
            return
        self._stop_playback()
        self._seek_frame(self.current_local_idx + delta)

    def _seek_frame(self, idx: int) -> None:
        if self.frame_source is None:
            return
        clamped = max(0, min(self.frame_source.num_frames - 1, idx))
        self.current_local_idx = clamped
        self.scrubber_var.set(clamped)
        self._render_frame()

    def _on_scrub(self, val: str) -> None:
        if self.frame_source is None:
            return
        idx = int(round(float(val)))
        if idx != self.current_local_idx:
            self.current_local_idx = max(0, min(self.frame_source.num_frames - 1, idx))
            self._render_frame()

    # ── Form & Validation ────────────────────────────────────────────────────

    def _populate_form_for_record(self, record_id: str) -> None:
        self._loading_form = True
        ann = self.store.get_annotation(record_id)
        if ann is None:
            self.rec_status_var.set("Record Status: Pending (not yet annotated)")
            self.outcome_var.set("")
            self.conf_var.set("High")
            self.reason_var.set("")
            self.notes_txt.delete("1.0", tk.END)
            self._rebuild_evidence_checkboxes("", [])
            self._update_reason_state("")
        else:
            ot = ann["outcome_type"]
            if ot == "risk_label":
                choice = str(ann["label"])
                badge = f"Already Annotated: {choice} (Rev {ann['revision_number']})"
            elif ot == "unassessable":
                choice = "Unassessable"
                badge = f"Already Annotated: Unassessable (Rev {ann['revision_number']})"
            else:
                choice = "Abstain / Uncertain"
                badge = f"Already Annotated: Abstained (Rev {ann['revision_number']})"
            self.rec_status_var.set(badge)
            self.outcome_var.set(choice)
            self.conf_var.set(str(ann["confidence"]))
            self.reason_var.set(ann["reason"] or "")
            self.notes_txt.delete("1.0", tk.END)
            if ann["notes"]:
                self.notes_txt.insert("1.0", str(ann["notes"]))
            self._rebuild_evidence_checkboxes(choice, ann["evidence_codes"])
            self._update_reason_state(choice)

        self.dirty = False
        self._loading_form = False

    def _rebuild_evidence_checkboxes(self, outcome_choice: str, selected_codes: list[str]) -> None:
        for w in self.ev_frame.winfo_children():
            w.destroy()
        self.ev_vars.clear()

        if outcome_choice in EVIDENCE_BY_CLASS:
            codes = EVIDENCE_BY_CLASS[outcome_choice]
            for c in codes:
                var = tk.BooleanVar(value=(c in selected_codes))
                self.ev_vars[c] = var
                ttk.Checkbutton(self.ev_frame, text=c, variable=var, command=self._on_evidence_toggle).pack(
                    anchor=tk.W
                )
            if outcome_choice == "Risky":
                self.ev_hint_var.set(
                    "Risky requires E_CRIT_CONGESTION + >=1 instability code. "
                    "If E_FALL_BLOCKAGE is selected, Notes must confirm critical congestion existed before the incident."
                )
            else:
                self.ev_hint_var.set("Select all observable evidence codes supporting this class.")
        elif outcome_choice in ("Unassessable", "Abstain / Uncertain"):
            self.ev_hint_var.set("No risk evidence codes for Unassessable or Abstain / Uncertain; provide a Reason below.")
        else:
            self.ev_hint_var.set("Select an outcome above.")

    def _update_reason_state(self, outcome_choice: str) -> None:
        if outcome_choice == "Unassessable":
            self.cb_reason.configure(state="normal", values=list(UNASSESSABLE_REASONS))
        elif outcome_choice == "Abstain / Uncertain":
            self.cb_reason.configure(state="normal", values=list(ABSTENTION_REASONS))
        else:
            self.cb_reason.configure(state="disabled", values=[])
            self.reason_var.set("")

    def _on_outcome_selected(self) -> None:
        choice = self.outcome_var.get()
        self._rebuild_evidence_checkboxes(choice, [])
        self._update_reason_state(choice)
        self._mark_dirty()

    def _on_evidence_toggle(self) -> None:
        self._mark_dirty()

    def _mark_dirty(self) -> None:
        if not self._loading_form:
            self.dirty = True

    def _confirm_discard_if_dirty(self) -> bool:
        if not self.dirty:
            return True
        return messagebox.askyesno(
            "Unsaved Changes",
            "You have unsaved changes on the current record. Discard them and navigate away?",
        )

    def _save_current(self) -> bool:
        if self.frame_source is None:
            return False
        choice = self.outcome_var.get()
        if not choice:
            messagebox.showerror("Validation Error", "Please select an outcome before saving.")
            return False
        codes = [c for c, v in self.ev_vars.items() if v.get()]
        conf = self.conf_var.get()
        reason = self.reason_var.get()
        notes = self.notes_txt.get("1.0", tk.END).strip()

        try:
            saved = self.store.save_annotation(
                manifest_row=self.frame_source.record,
                outcome_choice=choice,
                evidence_codes=codes,
                confidence=conf,
                reason=reason,
                notes=notes,
            )
        except ValueError as exc:
            messagebox.showerror("Validation Error", str(exc))
            return False

        self.dirty = False
        self._refresh_progress()
        self._populate_form_for_record(str(saved["record_id"]))
        return True

    def _save_and_next(self) -> None:
        if self._save_current():
            if self.current_pos < len(self.filtered_indices) - 1:
                self.current_pos += 1
                self._load_current_record()

    def _refresh_progress(self) -> None:
        p = self.store.get_progress_counts(len(self.manifest_df))
        self.progress_var.set(
            f"Reviewed: {p['reviewed']}/{p['total']}  |  Labelled: {p['labelled']}  |  "
            f"Unassessable: {p['unassessable']}  |  Abstained: {p['abstained']}  |  Pending: {p['pending']}"
        )

    # ── Secondary Windows & Export ───────────────────────────────────────────

    def _open_help_window(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Approved Phase 6.3.1 / 6.3.2 Annotation Criteria")
        win.geometry("680x560")
        txt = tk.Text(win, wrap=tk.WORD, padx=12, pady=12, font=("Segoe UI", 10))
        txt.insert("1.0", CRITERIA_HELP_TEXT)
        txt.configure(state="disabled")
        txt.pack(fill=tk.BOTH, expand=True)

    def _open_review_window(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Review Saved Annotations (Single Annotator)")
        win.geometry("1020x500")

        cols = ("record_id", "outcome_type", "label", "evidence_codes", "confidence", "reason", "rev", "updated_at")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for c, w in [
            ("record_id", 210),
            ("outcome_type", 95),
            ("label", 95),
            ("evidence_codes", 200),
            ("confidence", 80),
            ("reason", 150),
            ("rev", 45),
            ("updated_at", 140),
        ]:
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor=tk.W)

        saved = self.store.get_all_annotations()
        for rid, ann in saved.items():
            tree.insert(
                "",
                tk.END,
                values=(
                    rid,
                    ann["outcome_type"],
                    ann["label"] or "null",
                    ";".join(ann["evidence_codes"]),
                    ann["confidence"],
                    ann["reason"] or "",
                    ann["revision_number"],
                    ann["updated_at"],
                ),
            )
        tree.pack(fill=tk.BOTH, expand=True)
        ttk.Label(win, text="Double-click any row to jump to that record for review/editing.", padding=6).pack(
            anchor=tk.W
        )

        def on_dbl(_event: Any) -> None:
            sel = tree.selection()
            if not sel:
                return
            rid = str(tree.item(sel[0], "values")[0])
            if not self._confirm_discard_if_dirty():
                return
            self.f_dataset.set("All")
            self.f_segment.set("All")
            self.f_camera.set("All")
            self.f_zone.set("All")
            self.f_status.set("All")
            self._apply_filters(target_record_id=rid)
            win.destroy()

        tree.bind("<Double-1>", on_dbl)

    def _export_data(self) -> None:
        csv_p, jsonl_p = self.store.export_annotations(self.manifest_df, self.export_dir)
        messagebox.showinfo("Export Complete", f"Exported annotations to:\n{csv_p}\n{jsonl_p}")

    def _on_close(self) -> None:
        if not self._confirm_discard_if_dirty():
            return
        self._release_source()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    PilotAnnotatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

