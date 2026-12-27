"""Phase 6 Task 1: PETS2009 S2.L1 Counting Validation for YOLOv8n and CSRNet."""

import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[2]
CROWD_DENSITY_DIR = ROOT_DIR / "module_a" / "crowd_density"
if str(CROWD_DENSITY_DIR) not in sys.path:
    sys.path.insert(0, str(CROWD_DENSITY_DIR))

from evaluate_density_model import reconstruct_density_map  # noqa: E402
from model import CrowdDensityNet  # noqa: E402
from patch_dataset import PATCH_SIZE  # noqa: E402

FRAMES_DIR = ROOT_DIR / "data" / "raw" / "PETS-2009" / "frames" / "S2_L1_View001"
XML_PATH = ROOT_DIR / "data" / "raw" / "PETS-2009" / "annotations" / "PETS2009-S2L1.xml"
YOLO_WEIGHTS = ROOT_DIR / "models" / "person_detector_crowdhuman_yolov8n.pt"
CSRNET_WEIGHTS = ROOT_DIR / "models" / "crowd_density_best.pth"
OUTPUT_DIR = ROOT_DIR / "runs" / "module_a" / "phase6" / "pets_s2l1_count_validation"

# Match existing YOLOv8n video/image inference settings from module_a/person_detection/detect_people_video.py
YOLO_CONF = 0.25
YOLO_IMGSZ = 640
YOLO_MAX_DET = 500
TILE_BATCH_SIZE = 8


def parse_pets_xml(xml_path: Path, frames_dir: Path):
    """Parse PETS2009 S2.L1 XML, validate boxes/IDs, and align with image filenames."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag != "dataset":
        raise ValueError(f"Unexpected XML root tag: {root.tag}")

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    frame_map = {p.stem: p for p in frame_files}

    records = []
    seen_frame_ids = set()
    duplicate_id_frames = []
    invalid_boxes = 0

    for frame_el in root.findall("frame"):
        frame_id = int(frame_el.attrib["number"])
        if frame_id in seen_frame_ids:
            raise ValueError(f"Duplicate frame_id in XML: {frame_id}")
        seen_frame_ids.add(frame_id)

        stem = f"frame_{frame_id:04d}"
        if stem not in frame_map:
            raise FileNotFoundError(f"Missing image file for XML frame {frame_id}: {stem}.jpg")

        objs = frame_el.findall("objectlist/object")
        obj_ids = [o.attrib["id"] for o in objs]
        if len(obj_ids) != len(set(obj_ids)):
            duplicate_id_frames.append(frame_id)

        boxes = []
        for o in objs:
            box_el = o.find("box")
            if box_el is None:
                invalid_boxes += 1
                continue
            xc = float(box_el.attrib["xc"])
            yc = float(box_el.attrib["yc"])
            w = float(box_el.attrib["w"])
            h = float(box_el.attrib["h"])
            if not (np.isfinite([xc, yc, w, h]).all() and w > 0 and h > 0):
                invalid_boxes += 1
                continue
            boxes.append((o.attrib["id"], xc, yc, w, h))

        records.append({
            "frame_id": frame_id,
            "image_path": frame_map[stem],
            "gt_count": len(boxes),
            "gt_boxes": boxes,
        })

    records.sort(key=lambda r: r["frame_id"])
    if len(records) != len(frame_files):
        raise ValueError(f"Frame count mismatch: XML={len(records)}, images={len(frame_files)}")

    return records, {
        "duplicate_id_frames": duplicate_id_frames,
        "invalid_boxes": invalid_boxes,
    }


def load_csrnet_model(weights_path: Path, device: torch.device) -> CrowdDensityNet:
    """Load trained CrowdDensityNet checkpoint."""
    model = CrowdDensityNet().to(device)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def predict_csrnet_frame(model: CrowdDensityNet, image_bgr: np.ndarray, device: torch.device):
    """Run existing tile-based CSRNet inference on a single BGR image."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image_rgb.shape[:2]

    padded_h = max(PATCH_SIZE, ((orig_h + PATCH_SIZE - 1) // PATCH_SIZE) * PATCH_SIZE)
    padded_w = max(PATCH_SIZE, ((orig_w + PATCH_SIZE - 1) // PATCH_SIZE) * PATCH_SIZE)
    pad_h = padded_h - orig_h
    pad_w = padded_w - orig_w

    padded = cv2.copyMakeBorder(
        image_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

    grid_rows = padded_h // PATCH_SIZE
    grid_cols = padded_w // PATCH_SIZE

    tiles = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            patch = padded[r * PATCH_SIZE:(r + 1) * PATCH_SIZE, c * PATCH_SIZE:(c + 1) * PATCH_SIZE]
            tensor = torch.from_numpy(patch.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
            tiles.append(tensor)

    tiles_tensor = torch.stack(tiles)
    pred_tiles = []
    with torch.inference_mode():
        for start in range(0, tiles_tensor.shape[0], TILE_BATCH_SIZE):
            batch = tiles_tensor[start:start + TILE_BATCH_SIZE].to(device, non_blocking=True)
            preds = model(batch)
            if not torch.isfinite(preds).all():
                raise ValueError("Non-finite CSRNet prediction encountered.")
            pred_tiles.append(preds)

    pred_tiles = torch.cat(pred_tiles, dim=0)
    full_density = reconstruct_density_map(pred_tiles, grid_rows, grid_cols, orig_h, orig_w)
    count = float(full_density.sum().item())
    return count, full_density.squeeze(0).cpu().numpy()


def compute_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Compute MAE, RMSE, mean signed error (pred - gt), and mean counts."""
    signed_err = pred - gt
    abs_err = np.abs(signed_err)
    return {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(signed_err ** 2))),
        "mean_signed_error": float(np.mean(signed_err)),
        "mean_gt_count": float(np.mean(gt)),
        "mean_pred_count": float(np.mean(pred)),
        "min_pred_count": float(np.min(pred)),
        "max_pred_count": float(np.max(pred)),
        "max_abs_error": float(np.max(abs_err)),
    }


def save_plots(rows, out_dir: Path):
    """Generate GT vs Pred, absolute error, and model comparison plots."""
    frame_ids = np.array([r["frame_id"] for r in rows])
    gt = np.array([r["gt_count"] for r in rows], dtype=np.float64)
    yolo = np.array([r["yolo_count"] for r in rows], dtype=np.float64)
    csrnet = np.array([r["csrnet_count"] for r in rows], dtype=np.float64)
    yolo_ae = np.array([r["yolo_absolute_error"] for r in rows], dtype=np.float64)
    csrnet_ae = np.array([r["csrnet_absolute_error"] for r in rows], dtype=np.float64)

    # 1. YOLOv8n GT vs Pred
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(frame_ids, gt, label="Ground Truth", color="black", linewidth=1.5)
    ax.plot(frame_ids, yolo, label="YOLOv8n (CrowdHuman)", color="#1f77b4", linewidth=1.2, alpha=0.9)
    ax.set_title("PETS2009 S2.L1: Ground-Truth vs. YOLOv8n Predicted Count")
    ax.set_xlabel("Frame ID")
    ax.set_ylabel("Pedestrian Count")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "yolo_gt_vs_pred.png", dpi=150)
    plt.close(fig)

    # 2. CSRNet GT vs Pred
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(frame_ids, gt, label="Ground Truth", color="black", linewidth=1.5)
    ax.plot(frame_ids, csrnet, label="CSRNet (CrowdDensityNet)", color="#d62728", linewidth=1.2, alpha=0.9)
    ax.set_title("PETS2009 S2.L1: Ground-Truth vs. CSRNet Predicted Count")
    ax.set_xlabel("Frame ID")
    ax.set_ylabel("Pedestrian Count")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "csrnet_gt_vs_pred.png", dpi=150)
    plt.close(fig)

    # 3. Per-frame absolute error plots
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    axes[0].plot(frame_ids, yolo_ae, color="#1f77b4", linewidth=1.1)
    axes[0].set_title(f"YOLOv8n Per-Frame Absolute Error (MAE = {np.mean(yolo_ae):.3f})")
    axes[0].set_ylabel("|Pred - GT|")
    axes[0].grid(alpha=0.3)

    axes[1].plot(frame_ids, csrnet_ae, color="#d62728", linewidth=1.1)
    axes[1].set_title(f"CSRNet Per-Frame Absolute Error (MAE = {np.mean(csrnet_ae):.3f})")
    axes[1].set_xlabel("Frame ID")
    axes[1].set_ylabel("|Pred - GT|")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "absolute_error_plots.png", dpi=150)
    plt.close(fig)

    # 4. Comparison visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.plot(frame_ids, gt, label="Ground Truth", color="black", linewidth=1.5)
    ax1.plot(frame_ids, yolo, label="YOLOv8n", color="#1f77b4", linewidth=1.1, alpha=0.85)
    ax1.plot(frame_ids, csrnet, label="CSRNet", color="#d62728", linewidth=1.1, alpha=0.85)
    ax1.set_title("Per-Frame Count Comparison")
    ax1.set_xlabel("Frame ID")
    ax1.set_ylabel("Count")
    ax1.legend()
    ax1.grid(alpha=0.3)

    max_val = max(gt.max(), yolo.max(), csrnet.max()) * 1.05
    ax2.scatter(gt, yolo, s=12, alpha=0.5, label="YOLOv8n", color="#1f77b4")
    ax2.scatter(gt, csrnet, s=12, alpha=0.5, label="CSRNet", color="#d62728")
    ax2.plot([0, max_val], [0, max_val], "k--", linewidth=1, label="Ideal (y = x)")
    ax2.set_title("Predicted vs. Ground-Truth Scatter")
    ax2.set_xlabel("Ground-Truth Count")
    ax2.set_ylabel("Predicted Count")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=150)
    plt.close(fig)


def save_sample_visualizations(sample_items, out_dir: Path):
    """Save qualitative inspection frames with GT boxes, YOLO boxes, and CSRNet count."""
    sample_dir = out_dir / "sample_frames"
    sample_dir.mkdir(parents=True, exist_ok=True)

    for tag, item in sample_items:
        img = cv2.imread(str(item["image_path"]))
        # Draw GT boxes in green
        for _, xc, yc, w, h in item["gt_boxes"]:
            x1, y1 = int(round(xc - w / 2)), int(round(yc - h / 2))
            x2, y2 = int(round(xc + w / 2)), int(round(yc + h / 2))
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)

        # Draw YOLO boxes in blue
        for x1, y1, x2, y2 in item["yolo_boxes"]:
            cv2.rectangle(img, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (255, 120, 0), 2)

        label = (
            f"Frame {item['frame_id']:04d} ({tag}) | "
            f"GT={item['gt_count']} | YOLO={item['yolo_count']} | CSRNet={item['csrnet_count']:.2f}"
        )
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(img, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(sample_dir / f"frame_{item['frame_id']:04d}_{tag}.jpg"), img)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo_device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    records, xml_checks = parse_pets_xml(XML_PATH, FRAMES_DIR)
    print(f"Parsed {len(records)} aligned frames. Duplicate-ID frames: {len(xml_checks['duplicate_id_frames'])}, invalid boxes: {xml_checks['invalid_boxes']}")

    yolo_model = YOLO(str(YOLO_WEIGHTS))
    csrnet_model = load_csrnet_model(CSRNET_WEIGHTS, device)

    rows = []
    # Keep lightweight metadata for sample frame selection
    frame_cache = []

    for idx, rec in enumerate(records):
        img_path = rec["image_path"]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        yolo_res = yolo_model.predict(
            source=img_bgr,
            classes=[0],
            conf=YOLO_CONF,
            imgsz=YOLO_IMGSZ,
            max_det=YOLO_MAX_DET,
            device=yolo_device,
            verbose=False,
        )[0]
        yolo_boxes = yolo_res.boxes.xyxy.cpu().numpy().tolist() if len(yolo_res.boxes) > 0 else []
        yolo_count = int(len(yolo_boxes))

        csrnet_count, _ = predict_csrnet_frame(csrnet_model, img_bgr, device)

        gt_count = int(rec["gt_count"])
        yolo_signed = float(yolo_count - gt_count)
        csrnet_signed = float(csrnet_count - gt_count)

        row = {
            "frame_id": rec["frame_id"],
            "gt_count": gt_count,
            "yolo_count": yolo_count,
            "yolo_absolute_error": float(abs(yolo_signed)),
            "yolo_signed_error": yolo_signed,
            "csrnet_count": round(csrnet_count, 4),
            "csrnet_absolute_error": round(abs(csrnet_signed), 4),
            "csrnet_signed_error": round(csrnet_signed, 4),
        }
        rows.append(row)
        frame_cache.append({
            **rec,
            "yolo_count": yolo_count,
            "yolo_boxes": yolo_boxes,
            "csrnet_count": csrnet_count,
            "yolo_abs_err": abs(yolo_signed),
            "csrnet_abs_err": abs(csrnet_signed),
        })

        if (idx + 1) % 200 == 0 or (idx + 1) == len(records):
            print(f"Processed {idx + 1}/{len(records)} frames")

    # Write CSV
    csv_path = OUTPUT_DIR / "frame_count_comparison.csv"
    fieldnames = [
        "frame_id",
        "gt_count",
        "yolo_count",
        "yolo_absolute_error",
        "yolo_signed_error",
        "csrnet_count",
        "csrnet_absolute_error",
        "csrnet_signed_error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    gt_arr = np.array([r["gt_count"] for r in rows], dtype=np.float64)
    yolo_arr = np.array([r["yolo_count"] for r in rows], dtype=np.float64)
    csrnet_arr = np.array([r["csrnet_count"] for r in rows], dtype=np.float64)

    # Verification assertions
    assert len(rows) == 795, f"Expected 795 rows, got {len(rows)}"
    assert len({r["frame_id"] for r in rows}) == 795, "Duplicate frame_ids in output"
    assert np.isfinite(gt_arr).all() and np.isfinite(yolo_arr).all() and np.isfinite(csrnet_arr).all(), "Non-finite counts"

    summary = {
        "dataset": "PETS-2009 S2.L1 View_001",
        "note": "Sparse-crowd sequence; does not validate dense-crowd or Risky detection.",
        "frames_evaluated": len(rows),
        "total_gt_instances": int(gt_arr.sum()),
        "xml_integrity": xml_checks,
        "yolov8n": {
            "weights": str(YOLO_WEIGHTS.relative_to(ROOT_DIR)),
            "conf": YOLO_CONF,
            "imgsz": YOLO_IMGSZ,
            "classes": [0],
            **compute_metrics(gt_arr, yolo_arr),
        },
        "csrnet": {
            "weights": str(CSRNET_WEIGHTS.relative_to(ROOT_DIR)),
            "patch_size": PATCH_SIZE,
            **compute_metrics(gt_arr, csrnet_arr),
        },
    }

    summary_path = OUTPUT_DIR / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_plots(rows, OUTPUT_DIR)

    # Select 4 qualitative sample frames: min GT, median GT, max GT, max YOLO error
    sorted_by_gt = sorted(frame_cache, key=lambda x: x["gt_count"])
    sample_items = [
        ("min_gt", sorted_by_gt[0]),
        ("median_gt", sorted_by_gt[len(sorted_by_gt) // 2]),
        ("max_gt", sorted_by_gt[-1]),
        ("max_yolo_err", max(frame_cache, key=lambda x: x["yolo_abs_err"])),
    ]
    save_sample_visualizations(sample_items, OUTPUT_DIR)

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

