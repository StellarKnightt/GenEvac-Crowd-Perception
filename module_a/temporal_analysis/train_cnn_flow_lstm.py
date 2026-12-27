"""
train_cnn_flow_lstm.py — Stage 4: Approach B (Frozen CNN + Stage 1 Optical Flow + LSTM)
========================================================================================
GenEvac Module A | Phase 5: Temporal Crowd-Behaviour Analysis

Architecture (Trainable Classifier Only — Frozen ResNet18 Excluded)
--------------------------------------------------------------------
Inputs :
  - X_cnn  : (B, 8, 512) pre-extracted frozen ResNet18 features (Stage 1 .npy)
  - X_flow : (B, 8, 5)   Stage 1 0.5-second banner-masked optical-flow features:
                         [mean_motion, moving_pixel_percentage, mean_motion_delta,
                          dc_standardized, dc_valid]
Branches :
  - CNN branch   : Linear(512 -> 128) -> LayerNorm(128) -> ReLU -> Dropout(0.3)
  - Flow branch  : Linear(5 -> 16)    -> LayerNorm(16)  -> ReLU -> Dropout(0.2)
  - Fusion proj  : Concat(128 + 16 = 144) -> Linear(144 -> 128) -> LayerNorm(128)
                   -> ReLU -> Dropout(0.3)
  - LSTM         : input_size=128, hidden_size=64, num_layers=1, batch_first=True
  - Head         : Dropout(0.3) -> Linear(64 -> 1) -> scalar logit

Total trainable classifier parameters: 134,593 (vs. 115,649 in Approach A; +18,944).
Note: Frozen ResNet18 (~11.18M params) is NOT instantiated or included in this count.

Experimental Protocol
---------------------
- Exact same 433 sequences, 3 LOVO folds, 11 LOSO folds, and endpoint weak labels.
- Train-only standardization:
    * CNN (512-D): mean/std fitted on training-fold steps only.
    * Flow continuous (mean_motion, moving_pixel_percentage, mean_motion_delta):
      mean/std fitted on training-fold steps only.
    * directional_consistency: gated by moving_pixel_percentage >= 0.50% (Stage 2
      threshold). mean/std fitted on training-fold steps with dc_valid == 1.0 only;
      gated steps (dc_valid == 0.0) are set to 0.0 in standardized space.
    * dc_valid (0.0 or 1.0) is passed unscaled.
- pos_weight computed from training fold only.
- AdamW(lr=1e-3, weight_decay=1e-3), batch_size=16, max_epochs=40, patience=8,
  checkpoint selected by minimum val_loss, fixed threshold=0.5, seed=42.
- Corrected OOF evaluation: direct CM F1 (2*TP/(2*TP+FP+FN), 2*TN/(2*TN+FP+FN)),
  all folds included in unweighted fold means, pooled OOF over 433 unique seq_ids.
- 3-way comparison against Stage 2 and Approach A (loaded from existing files,
  never retrained or modified).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore", category=UserWarning)

# Reuse Stage 3A corrected metric & cache helpers without modifying Stage 3A files
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_cnn_lstm_oof import compute_metrics_corrected, _safe_mean  # noqa: E402
from train_cnn_lstm import load_cnn_cache  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TA_RUNS_DIR  = PROJECT_ROOT / "runs/module_a/temporal_analysis"
S1_FEAT_CSV  = TA_RUNS_DIR / "umn_05s_features.csv"
MANIFEST_CSV = TA_RUNS_DIR / "approach_a_cnn_lstm/sequence_manifest.csv"
SPLIT_JSON   = TA_RUNS_DIR / "approach_a_cnn_lstm/split_manifest.json"
S2_COMP_JSON = TA_RUNS_DIR / "approach_a_cnn_lstm/stage2_comparison_corrected.json"
OUT_DIR      = TA_RUNS_DIR / "approach_b_cnn_flow_lstm"

# ---------------------------------------------------------------------------
# Hyperparameters & Constants
# ---------------------------------------------------------------------------
SEQ_LEN          = 8
CNN_DIM          = 512
FLOW_DIM         = 5
CNN_PROJ_DIM     = 128
FLOW_PROJ_DIM    = 16
FUSION_DIM       = 128
LSTM_HIDDEN      = 64
CNN_DROPOUT      = 0.3
FLOW_DROPOUT     = 0.2
FUSION_DROPOUT   = 0.3
HEAD_DROPOUT     = 0.3
DC_MIN_MOV_PCT   = 0.50   # Established Phase 5 Stage 2 threshold
LR               = 1e-3
WEIGHT_DECAY     = 1e-3
BATCH_SIZE       = 16
MAX_EPOCHS       = 40
PATIENCE         = 8
THRESHOLD        = 0.5
SEED             = 42

FLOW_CONT_COLS = ["mean_motion", "moving_pixel_percentage", "mean_motion_delta"]
DC_COL         = "directional_consistency"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class FrozenCnnFlowLstm(nn.Module):
    """
    Two-branch fusion classifier operating on pre-extracted frozen CNN features
    (512-D) and Stage 1 0.5s banner-masked optical-flow features (5-D).
    """

    def __init__(self) -> None:
        super().__init__()
        self.cnn_proj = nn.Sequential(
            nn.Linear(CNN_DIM, CNN_PROJ_DIM),
            nn.LayerNorm(CNN_PROJ_DIM),
            nn.ReLU(),
            nn.Dropout(CNN_DROPOUT),
        )
        self.flow_proj = nn.Sequential(
            nn.Linear(FLOW_DIM, FLOW_PROJ_DIM),
            nn.LayerNorm(FLOW_PROJ_DIM),
            nn.ReLU(),
            nn.Dropout(FLOW_DROPOUT),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(CNN_PROJ_DIM + FLOW_PROJ_DIM, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM),
            nn.ReLU(),
            nn.Dropout(FUSION_DROPOUT),
        )
        self.lstm = nn.LSTM(
            input_size=FUSION_DIM,
            hidden_size=LSTM_HIDDEN,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(LSTM_HIDDEN, 1),
        )

    def forward(self, x_cnn: torch.Tensor, x_flow: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_cnn : (B, 8, 512) standardized frozen ResNet18 features
            x_flow: (B, 8, 5)   standardized & gated optical-flow features
        Returns:
            logit : (B,)
        """
        B, T, _ = x_cnn.shape
        h_cnn = self.cnn_proj(x_cnn.reshape(B * T, CNN_DIM)).reshape(B, T, CNN_PROJ_DIM)
        h_flow = self.flow_proj(x_flow.reshape(B * T, FLOW_DIM)).reshape(B, T, FLOW_PROJ_DIM)
        h_cat = torch.cat([h_cnn, h_flow], dim=-1)  # (B, 8, 144)
        h_fused = self.fusion_proj(h_cat.reshape(B * T, CNN_PROJ_DIM + FLOW_PROJ_DIM)).reshape(
            B, T, FUSION_DIM
        )
        out, _ = self.lstm(h_fused)                 # (B, 8, 64)
        logit = self.head(out[:, -1, :]).squeeze(1) # (B,)
        return logit

    def count_trainable_parameters(self) -> dict[str, int]:
        """Return trainable classifier parameter counts (excludes frozen ResNet18)."""
        counts = {
            "cnn_proj": sum(p.numel() for p in self.cnn_proj.parameters() if p.requires_grad),
            "flow_proj": sum(p.numel() for p in self.flow_proj.parameters() if p.requires_grad),
            "fusion_proj": sum(p.numel() for p in self.fusion_proj.parameters() if p.requires_grad),
            "lstm": sum(p.numel() for p in self.lstm.parameters() if p.requires_grad),
            "head": sum(p.numel() for p in self.head.parameters() if p.requires_grad),
        }
        counts["total_trainable_classifier"] = sum(counts.values())
        return counts


# ---------------------------------------------------------------------------
# Optical-flow loading & alignment verification
# ---------------------------------------------------------------------------
def load_and_verify_flow_cache(
    manifest: pd.DataFrame, cnn_cache: dict[int, np.ndarray]
) -> dict[int, np.ndarray]:
    """
    Load Stage 1 0.5s banner-masked optical-flow features per scenario as (N_s, 5)
    float32 arrays: [mean_motion, moving_pixel_percentage, mean_motion_delta,
    directional_consistency, dc_valid].

    Asserts exact chronological 1:1 alignment with CNN arrays and all 433 sequences.
    """
    s1 = pd.read_csv(str(S1_FEAT_CSV))
    assert s1.shape[0] == 510, f"Expected 510 Stage 1 rows, got {s1.shape[0]}"
    assert "weak_banner_label" not in s1.columns, "weak_banner_label must not be in features CSV"

    flow_cache: dict[int, np.ndarray] = {}
    for s in range(1, 12):
        sub = s1[s1["scenario_id"] == s].sort_values("window_idx").reset_index(drop=True)
        n_win = len(sub)
        assert n_win == cnn_cache[s].shape[0], f"S{s:02d}: Stage 1 rows != CNN rows"
        assert (sub["window_idx"].values == np.arange(n_win)).all(), f"S{s:02d}: non-sequential window_idx"
        assert float(sub.loc[0, "mean_motion_delta"]) == 0.0, f"S{s:02d}: window 0 delta != 0.0"

        dc_valid = (sub["moving_pixel_percentage"].values >= DC_MIN_MOV_PCT).astype(np.float32)
        dc_raw = sub[DC_COL].values.astype(np.float32)
        # Preserve unavailable/gated DC as NaN until train-only standardization
        dc_masked = np.where(dc_valid == 1.0, dc_raw, np.nan).astype(np.float32)

        arr = np.column_stack([
            sub["mean_motion"].values.astype(np.float32),
            sub["moving_pixel_percentage"].values.astype(np.float32),
            sub["mean_motion_delta"].values.astype(np.float32),
            dc_masked,
            dc_valid,
        ]).astype(np.float32)
        assert not np.isnan(arr[:, :3]).any(), f"S{s:02d}: NaN in continuous flow features"
        assert not np.isnan(arr[:, 4]).any(), f"S{s:02d}: NaN in dc_valid"
        flow_cache[s] = arr

    # Verify every sequence in manifest maps cleanly to 8 consecutive Stage 1 windows
    for _, row in manifest.iterrows():
        s = int(row["scenario_id"])
        ctx = int(row["context_start_window_idx"])
        ep = int(row["endpoint_window_idx"])
        assert ep == ctx + SEQ_LEN - 1, f"seq_id {row['seq_id']}: span != 8"
        sub = s1[(s1["scenario_id"] == s) & (s1["window_idx"] >= ctx) & (s1["window_idx"] <= ep)]
        assert len(sub) == SEQ_LEN, f"seq_id {row['seq_id']}: matched {len(sub)} Stage 1 windows"
        assert int(sub.iloc[0]["start_frame"]) == int(row["start_frame"])
        assert int(sub.iloc[-1]["end_frame"]) == int(row["end_frame"])

    return flow_cache


# ---------------------------------------------------------------------------
# Train-only scaling & Dataset
# ---------------------------------------------------------------------------
def fit_scalers_train_only(
    train_rows: pd.DataFrame,
    cnn_cache: dict[int, np.ndarray],
    flow_cache: dict[int, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Fit CNN (512-D) and optical-flow (3-D continuous + gated DC) scalers strictly
    on training-fold sequences. Never touches validation or test rows.
    """
    cnn_vecs, flow_vecs = [], []
    for _, row in train_rows.iterrows():
        s = int(row["scenario_id"])
        ctx = int(row["context_start_window_idx"])
        cnn_vecs.append(cnn_cache[s][ctx : ctx + SEQ_LEN])
        flow_vecs.append(flow_cache[s][ctx : ctx + SEQ_LEN])

    cnn_stack = np.concatenate(cnn_vecs, axis=0)   # (n_steps, 512)
    flow_stack = np.concatenate(flow_vecs, axis=0) # (n_steps, 5)

    cnn_mean = cnn_stack.mean(axis=0).astype(np.float32)
    cnn_std = (cnn_stack.std(axis=0) + 1e-8).astype(np.float32)

    cont_mean = flow_stack[:, :3].mean(axis=0).astype(np.float32)
    cont_std = (flow_stack[:, :3].std(axis=0) + 1e-8).astype(np.float32)

    valid_mask = flow_stack[:, 4] == 1.0
    assert valid_mask.sum() > 0, "Training fold has zero valid directional_consistency steps"
    dc_valid_vals = flow_stack[valid_mask, 3]
    assert not np.isnan(dc_valid_vals).any(), "NaN in valid DC values"
    dc_mean = np.float32(dc_valid_vals.mean())
    dc_std = np.float32(dc_valid_vals.std() + 1e-8)

    return {
        "cnn_mean": cnn_mean,
        "cnn_std": cnn_std,
        "flow_cont_mean": cont_mean,
        "flow_cont_std": cont_std,
        "dc_mean": np.array([dc_mean], dtype=np.float32),
        "dc_std": np.array([dc_std], dtype=np.float32),
    }


class CnnFlowSequenceDataset(Dataset):
    """Loads 8-step CNN + Stage 1 optical-flow sequences with train-only scaling."""

    def __init__(
        self,
        seq_rows: pd.DataFrame,
        cnn_cache: dict[int, np.ndarray],
        flow_cache: dict[int, np.ndarray],
        scalers: dict[str, np.ndarray],
    ) -> None:
        self.rows = seq_rows.reset_index(drop=True)
        self.cnn_cache = cnn_cache
        self.flow_cache = flow_cache
        self.scalers = scalers

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        s = int(row["scenario_id"])
        ctx = int(row["context_start_window_idx"])
        lbl = float(row["weak_banner_label"])

        x_cnn = self.cnn_cache[s][ctx : ctx + SEQ_LEN].copy()
        x_cnn = (x_cnn - self.scalers["cnn_mean"]) / self.scalers["cnn_std"]

        raw_flow = self.flow_cache[s][ctx : ctx + SEQ_LEN].copy()
        x_flow = np.zeros((SEQ_LEN, FLOW_DIM), dtype=np.float32)
        x_flow[:, :3] = (raw_flow[:, :3] - self.scalers["flow_cont_mean"]) / self.scalers["flow_cont_std"]

        dc_valid = raw_flow[:, 4]
        dc_mean = float(self.scalers["dc_mean"][0])
        dc_std = float(self.scalers["dc_std"][0])
        # Standardize valid DC; set gated steps (dc_valid == 0) to 0.0 (train-fold mean)
        dc_norm = np.where(dc_valid == 1.0, (raw_flow[:, 3] - dc_mean) / dc_std, 0.0).astype(np.float32)
        x_flow[:, 3] = dc_norm
        x_flow[:, 4] = dc_valid

        assert not np.isnan(x_cnn).any(), "NaN in standardized CNN input"
        assert not np.isnan(x_flow).any(), "NaN in standardized flow input"
        return torch.from_numpy(x_cnn), torch.from_numpy(x_flow), torch.tensor(lbl, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Smoke Test (no full training, no checkpoint output)
# ---------------------------------------------------------------------------
def run_smoke_test() -> int:
    print("=" * 70)
    print("  Stage 4 Approach B — Static, Alignment & Smoke Test")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    set_seed(SEED)

    manifest = pd.read_csv(str(MANIFEST_CSV)).sort_values("seq_id").reset_index(drop=True)
    with open(str(SPLIT_JSON)) as f:
        splits = json.load(f)
    assert len(manifest) == 433

    cnn_cache = load_cnn_cache()
    flow_cache = load_and_verify_flow_cache(manifest, cnn_cache)
    print("[OK] 433 sequences aligned 1:1 with CNN (512-D) and Stage 1 flow (5-D).")

    # Verify train-only preprocessing on LOVO Fold 1
    f1 = splits["lovo"]["fold_1"]
    train_rows = manifest[manifest["seq_id"].isin(f1["train"]["seq_ids"])].copy()
    val_rows = manifest[manifest["seq_id"].isin(f1["val"]["seq_ids"])].copy()
    test_rows = manifest[manifest["seq_id"].isin(f1["test"]["seq_ids"])].copy()
    assert set(train_rows["scenario_id"]).isdisjoint(set(val_rows["scenario_id"]))
    assert set(train_rows["scenario_id"]).isdisjoint(set(test_rows["scenario_id"]))

    scalers = fit_scalers_train_only(train_rows, cnn_cache, flow_cache)
    train_ds = CnnFlowSequenceDataset(train_rows, cnn_cache, flow_cache, scalers)
    val_ds = CnnFlowSequenceDataset(val_rows, cnn_cache, flow_cache, scalers)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    x_cnn_b, x_flow_b, y_b = next(iter(train_loader))
    assert x_cnn_b.shape == (BATCH_SIZE, SEQ_LEN, CNN_DIM)
    assert x_flow_b.shape == (BATCH_SIZE, SEQ_LEN, FLOW_DIM)
    assert y_b.shape == (BATCH_SIZE,)
    print(f"[OK] Batch shapes: x_cnn={tuple(x_cnn_b.shape)}, x_flow={tuple(x_flow_b.shape)}, y={tuple(y_b.shape)}")

    # Check gated DC handling across val_ds
    gated_count = 0
    for i in range(len(val_ds)):
        _, xf, _ = val_ds[i]
        mask0 = xf[:, 4] == 0.0
        if mask0.any():
            gated_count += int(mask0.sum().item())
            assert torch.all(xf[mask0, 3] == 0.0), "Gated DC step is not 0.0 in standardized space"
    print(f"[OK] Train-only scaling & DC gating verified (val gated steps={gated_count}).")

    # Model forward + backward smoke test
    model = FrozenCnnFlowLstm().to(device)
    param_counts = model.count_trainable_parameters()
    print("[OK] Trainable classifier parameters (excluding frozen ResNet18):", param_counts)

    n_pos = int(train_rows["weak_banner_label"].sum())
    n_neg = len(train_rows) - n_pos
    pw = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    model.train()
    optimizer.zero_grad()
    logits = model(x_cnn_b.to(device), x_flow_b.to(device))
    assert logits.shape == (BATCH_SIZE,)
    loss = criterion(logits, y_b.to(device))
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) == sum(1 for p in model.parameters() if p.requires_grad)
    optimizer.step()

    print(f"[OK] Forward/backward smoke test passed: loss={loss.item():.5f}, grad_tensors={len(grad_norms)}")
    print("SMOKE TEST COMPLETE — full 14-fold training not started.")
    return 0


# ---------------------------------------------------------------------------
# Full Training & Evaluation (run only when approved)
# ---------------------------------------------------------------------------
def train_one_fold(
    fold_name: str,
    train_rows: pd.DataFrame,
    val_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
    cnn_cache: dict[int, np.ndarray],
    flow_cache: dict[int, np.ndarray],
    out_dir: Path,
    device: torch.device,
) -> tuple[dict, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    scalers = fit_scalers_train_only(train_rows, cnn_cache, flow_cache)
    np.savez(str(out_dir / "scalers.npz"), **scalers)

    train_ds = CnnFlowSequenceDataset(train_rows, cnn_cache, flow_cache, scalers)
    val_ds = CnnFlowSequenceDataset(val_rows, cnn_cache, flow_cache, scalers)
    test_ds = CnnFlowSequenceDataset(test_rows, cnn_cache, flow_cache, scalers)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    n_pos = int(train_rows["weak_banner_label"].sum())
    n_neg = len(train_rows) - n_pos
    pw = torch.tensor([n_neg / n_pos if n_pos > 0 else 1.0], dtype=torch.float32, device=device)

    model = FrozenCnnFlowLstm().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    best_val_loss = float("inf")
    best_epoch = 0
    patience_count = 0
    train_losses, val_losses = [], []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        for xc, xf, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xc.to(device), xf.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * len(yb)
        train_loss = ep_loss / len(train_ds)

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for xc, xf, yb in val_loader:
                loss = criterion(model(xc.to(device), xf.to(device)), yb.to(device))
                v_loss += loss.item() * len(yb)
        val_loss = v_loss / len(val_ds)

        train_losses.append(round(train_loss, 6))
        val_losses.append(round(val_loss, 6))

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_count = 0
            torch.save(model.state_dict(), str(out_dir / "best_model.pt"))
        else:
            patience_count += 1

        if patience_count >= PATIENCE:
            break

    training_log = {
        "fold": fold_name,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "total_epochs_run": epoch,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "pos_weight": round(pw.item(), 4),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_train_pos": n_pos,
        "n_train_neg": n_neg,
        "trainable_classifier_params": model.count_trainable_parameters(),
    }
    with open(str(out_dir / "training_log.json"), "w") as f:
        json.dump(training_log, f, indent=2)

    fig, ax = plt.subplots(figsize=(8, 4))
    epochs_x = list(range(1, len(train_losses) + 1))
    ax.plot(epochs_x, train_losses, label="Train loss", color="steelblue")
    ax.plot(epochs_x, val_losses, label="Val loss", color="darkorange")
    ax.axvline(best_epoch, color="red", linestyle="--", linewidth=0.8, label=f"Best epoch={best_epoch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCEWithLogitsLoss")
    ax.set_title(f"{fold_name} — Loss curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(out_dir / "loss_curve.png"), dpi=120)
    plt.close(fig)

    model.load_state_dict(torch.load(str(out_dir / "best_model.pt"), map_location=device, weights_only=True))
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for xc, xf, yb in test_loader:
            all_logits.append(model(xc.to(device), xf.to(device)).cpu().numpy())
            all_labels.append(yb.numpy())

    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels).astype(int)
    all_probs = torch.sigmoid(torch.from_numpy(all_logits)).numpy()
    all_preds = (all_probs >= THRESHOLD).astype(int)

    metrics = compute_metrics_corrected(all_labels, all_preds)
    metrics["fold"] = fold_name
    metrics["threshold"] = THRESHOLD
    metrics["best_epoch"] = best_epoch
    metrics["best_val_loss"] = round(best_val_loss, 6)

    test_idx = test_rows.reset_index(drop=True)
    per_scen = {}
    for s in sorted(test_idx["scenario_id"].unique()):
        mask = (test_idx["scenario_id"] == s).values
        per_scen[f"scenario_{s:02d}"] = compute_metrics_corrected(all_labels[mask], all_preds[mask])
    metrics["per_scenario"] = per_scen

    with open(str(out_dir / "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    oof_rows = pd.DataFrame({
        "seq_id": test_idx["seq_id"].astype(int),
        "scenario_id": test_idx["scenario_id"].astype(int),
        "camera_view": test_idx["camera_view"].astype(int),
        "endpoint_window_idx": test_idx["endpoint_window_idx"].astype(int),
        "end_seconds": test_idx["end_seconds"].astype(float),
        "fold": fold_name,
        "weak_banner_label": all_labels,
        "pred_logit": np.round(all_logits, 6),
        "pred_prob": np.round(all_probs, 6),
        "pred_label": all_preds,
    })
    return metrics, oof_rows


def run_full_training() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = pd.read_csv(str(MANIFEST_CSV)).sort_values("seq_id").reset_index(drop=True)
    with open(str(SPLIT_JSON)) as f:
        splits = json.load(f)
    cnn_cache = load_cnn_cache()
    flow_cache = load_and_verify_flow_cache(manifest, cnn_cache)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aggregates = {}

    for split_type, split_key, subdir in [("LOVO", "lovo", "lovo"), ("LOSO", "loso", "loso")]:
        fold_metrics_map = {}
        oof_parts = []
        for fold_key, fold_def in splits[split_key].items():
            fold_name = f"{split_type}_{fold_key}"
            tr = manifest[manifest["seq_id"].isin(fold_def["train"]["seq_ids"])].copy()
            va = manifest[manifest["seq_id"].isin(fold_def["val"]["seq_ids"])].copy()
            te = manifest[manifest["seq_id"].isin(fold_def["test"]["seq_ids"])].copy()
            m, oof_part = train_one_fold(
                fold_name, tr, va, te, cnn_cache, flow_cache, OUT_DIR / subdir / fold_key, device
            )
            fold_metrics_map[fold_name] = m
            oof_parts.append(oof_part)

        oof_df = pd.concat(oof_parts, ignore_index=True).sort_values("seq_id").reset_index(drop=True)
        assert len(oof_df) == 433 and oof_df["seq_id"].nunique() == 433
        oof_df.to_csv(str(OUT_DIR / f"{split_key}_oof_predictions.csv"), index=False)

        pooled_overall = compute_metrics_corrected(
            oof_df["weak_banner_label"].values, oof_df["pred_label"].values
        )
        pooled_per_view = {
            f"view_{v}": compute_metrics_corrected(
                oof_df[oof_df["camera_view"] == v]["weak_banner_label"].values,
                oof_df[oof_df["camera_view"] == v]["pred_label"].values,
            )
            for v in [1, 2, 3]
        }
        pooled_per_scen = {
            f"scenario_{s:02d}": compute_metrics_corrected(
                oof_df[oof_df["scenario_id"] == s]["weak_banner_label"].values,
                oof_df[oof_df["scenario_id"] == s]["pred_label"].values,
            )
            for s in range(1, 12)
        }
        fl = list(fold_metrics_map.values())
        unweighted = {
            "n_folds": len(fl),
            "mean_macro_f1": _safe_mean([m["macro_f1"] for m in fl]),
            "mean_pos_f1": _safe_mean([m["positive_class"]["f1"] for m in fl]),
            "mean_pos_precision": _safe_mean([m["positive_class"]["precision"] for m in fl]),
            "mean_pos_recall": _safe_mean([m["positive_class"]["recall"] for m in fl]),
            "mean_neg_f1": _safe_mean([m["negative_class"]["f1"] for m in fl]),
            "mean_neg_recall": _safe_mean([m["negative_class"]["recall"] for m in fl]),
            "mean_fpr": _safe_mean([m["fpr"] for m in fl]),
            "mean_accuracy": _safe_mean([m["accuracy"] for m in fl]),
        }
        agg = {
            "split_type": split_type,
            "pooled_out_of_fold": {
                "n_unique_seq_ids": 433,
                "overall": pooled_overall,
                "per_view": pooled_per_view,
                "per_scenario": pooled_per_scen,
            },
            "unweighted_fold_mean": unweighted,
            "per_fold": fold_metrics_map,
        }
        with open(str(OUT_DIR / f"{split_key}_aggregate.json"), "w") as f:
            json.dump(agg, f, indent=2)
        aggregates[split_key] = agg

    # 3-way comparison (loading existing Stage 2 + Approach A without modifying them)
    with open(str(S2_COMP_JSON)) as f:
        s2_comp = json.load(f)

    three_way = {
        "comparison_note": (
            "Evaluated on the exact same 433 endpoint seq_ids (75 positive, 358 negative). "
            "Stage 2 and Approach A loaded from existing verified outputs without retraining."
        ),
        "stage2_causal_temporal_baseline": s2_comp["stage2_causal_temporal_baseline"],
        "approach_a_cnn_lstm_lovo_pooled_oof": s2_comp["stage3a_cnn_lstm_lovo_pooled_oof"],
        "approach_a_cnn_lstm_lovo_fold_mean": s2_comp["stage3a_cnn_lstm_lovo_fold_mean"],
        "approach_a_cnn_lstm_loso_pooled_oof": s2_comp["stage3a_cnn_lstm_loso_pooled_oof"],
        "approach_a_cnn_lstm_loso_fold_mean": s2_comp["stage3a_cnn_lstm_loso_fold_mean"],
        "approach_b_cnn_flow_lstm_lovo_pooled_oof": aggregates["lovo"]["pooled_out_of_fold"],
        "approach_b_cnn_flow_lstm_lovo_fold_mean": aggregates["lovo"]["unweighted_fold_mean"],
        "approach_b_cnn_flow_lstm_loso_pooled_oof": aggregates["loso"]["pooled_out_of_fold"],
        "approach_b_cnn_flow_lstm_loso_fold_mean": aggregates["loso"]["unweighted_fold_mean"],
    }
    with open(str(OUT_DIR / "stage2_approach_a_b_comparison.json"), "w") as f:
        json.dump(three_way, f, indent=2)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Approach B: Frozen CNN + Stage 1 Flow + LSTM")
    parser.add_argument("--smoke-test", action="store_true", help="Run static, alignment, and 1-batch smoke test only.")
    args = parser.parse_args()
    if args.smoke_test:
        return run_smoke_test()
    return run_full_training()


if __name__ == "__main__":
    sys.exit(main())

