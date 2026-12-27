"""Phase 6: Automated visual and trajectory inspection of HERMES_Bottleneck."""

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
HERMES_DIR = ROOT_DIR / "data" / "raw" / "HERMES_Bottleneck"
OUT_DIR = ROOT_DIR / "runs" / "module_a" / "phase6" / "hermes_visual_inspection"


def extract_frames_by_indices(video_path: Path, frame_indices: list[int]):
    """Read specific frame indices from a video using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    extracted = []
    for idx in frame_indices:
        if idx >= total:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError(f"Failed to decode frame {idx} from {video_path}")
        extracted.append((idx, idx / fps, frame))
    cap.release()
    return extracted, fps, total


def make_contact_sheet(items, title: str, out_path: Path, cols: int = 3):
    """Build a labelled contact sheet image from (frame_idx, timestamp_s, bgr_img)."""
    if not items:
        raise ValueError(f"No frames extracted for {title}")
    h, w = items[0][2].shape[:2]
    thumb_w, thumb_h = 480, int(480 * h / w)
    rows = (len(items) + cols - 1) // cols
    header_h = 44
    canvas = np.full((header_h + rows * thumb_h, cols * thumb_w, 3), 24, dtype=np.uint8)
    cv2.putText(canvas, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    for i, (fidx, ts, img) in enumerate(items):
        r, c = divmod(i, cols)
        resized = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        label = f"Frame {fidx} ({ts:.2f}s)"
        cv2.rectangle(resized, (0, 0), (235, 30), (0, 0, 0), -1)
        cv2.putText(resized, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        y0 = header_h + r * thumb_h
        x0 = c * thumb_w
        canvas[y0:y0 + thumb_h, x0:x0 + thumb_w] = resized

    cv2.imwrite(str(out_path), canvas)


def plot_representative_trajectories(txt_path: Path, out_path: Path):
    """Plot X-Y trajectories in metres for representative long-track pedestrians."""
    arr = np.loadtxt(txt_path)
    ids = arr[:, 0].astype(int)
    frames = arr[:, 1].astype(int)
    x_m = arr[:, 2] / 100.0
    y_m = arr[:, 3] / 100.0

    uids = np.unique(ids)
    # Compute net displacement across all pedestrians
    all_dx, all_dy = [], []
    long_pids = []
    for uid in uids:
        m = ids == uid
        order = np.argsort(frames[m])
        xs, ys = x_m[m][order], y_m[m][order]
        dx, dy = float(xs[-1] - xs[0]), float(ys[-1] - ys[0])
        all_dx.append(dx)
        all_dy.append(dy)
        if len(xs) >= 250:
            long_pids.append((uid, xs, ys, dx, dy))

    step = max(1, len(long_pids) // 10)
    selected = long_pids[:step * 10:step][:10]

    fig, ax = plt.subplots(figsize=(7, 9))
    # Draw ao-240-400 bottleneck walls from metadata wkt_geometry (in metres)
    # Left wall: (-3.05,-0.5) to (-0.3,0.5), Right wall: (2.1,-0.5) to (4.45,0.5)
    ax.add_patch(plt.Rectangle((-3.05, -0.5), 2.75, 1.0, color="gray", alpha=0.45, label="Bottleneck walls (wkt_geometry)"))
    ax.add_patch(plt.Rectangle((2.10, -0.5), 2.35, 1.0, color="gray", alpha=0.45))

    cmap = plt.get_cmap("tab10")
    for idx, (uid, xs, ys, dx, dy) in enumerate(selected):
        color = cmap(idx % 10)
        ax.plot(xs, ys, color=color, linewidth=1.4, alpha=0.85, label=f"ID {uid} (dy={dy:+.2f}m)")
        ax.scatter(xs[0], ys[0], color=color, marker="o", s=35, zorder=5)
        ax.scatter(xs[-1], ys[-1], color=color, marker="^", s=45, zorder=5)

    ax.set_title("ao-240-400 Representative Trajectories (o = start, ^ = end)")
    ax.set_xlabel("X (metres)")
    ax.set_ylabel("Y (metres)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "total_pedestrians": int(len(uids)),
        "mean_dx_m": float(np.mean(all_dx)),
        "mean_dy_m": float(np.mean(all_dy)),
        "median_dy_m": float(np.median(all_dy)),
        "pct_negative_dy": float(np.mean(np.array(all_dy) < 0) * 100.0),
        "pct_positive_dy": float(np.mean(np.array(all_dy) > 0) * 100.0),
        "selected_samples": [
            {"id": int(uid), "n_frames": int(len(xs)), "dx_m": round(dx, 3), "dy_m": round(dy, 3)}
            for uid, xs, ys, dx, dy in selected
        ],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1: ao-240-400 CAM1 and CAM2 at ~0, 1, 2, 3, 31 seconds (frames 0, 16, 32, 48, 496)
    t1_indices = [0, 16, 32, 48, 496]
    for cam in ["cam1", "cam2"]:
        vp = HERMES_DIR / "videos" / f"2009bottleneck_video_{cam}" / "ao-240-400.wmv"
        items, fps, total = extract_frames_by_indices(vp, t1_indices)
        make_contact_sheet(
            items,
            f"ao-240-400 {cam.upper()} (total={total}f @ {fps:.1f}fps)",
            OUT_DIR / f"ao240_{cam}_contact_sheet.jpg",
            cols=3,
        )

    # Task 2: ao-500-400 CAM1 at 0, 15, 30, 45, 60, 70, 75.625 (frame 1210), 85s
    t2_indices = [0, 240, 480, 720, 960, 1120, 1210, 1360]
    vp500 = HERMES_DIR / "videos" / "2009bottleneck_video_cam1" / "ao-500-400.wmv"
    items500, fps500, total500 = extract_frames_by_indices(vp500, t2_indices)
    make_contact_sheet(
        items500,
        f"ao-500-400 CAM1 (total={total500}f @ {fps500:.1f}fps, traj starts f1210)",
        OUT_DIR / "ao500_cam1_contact_sheet.jpg",
        cols=4,
    )

    # Task 3: Coordinate direction across all 5 runs + plot for ao-240-400
    traj_stats = plot_representative_trajectories(
        HERMES_DIR / "trajectories" / "2009bottleneck_trajectories_txt" / "ao-240-400.txt",
        OUT_DIR / "ao240_representative_trajectories.png",
    )

    all_runs_dir = {}
    for r in ["ao-240-400", "ao-300-400", "ao-360-400", "ao-440-400", "ao-500-400"]:
        arr = np.loadtxt(HERMES_DIR / "trajectories" / "2009bottleneck_trajectories_txt" / f"{r}.txt")
        ids, frames, y_m = arr[:, 0].astype(int), arr[:, 1].astype(int), arr[:, 3] / 100.0
        dys = []
        for uid in np.unique(ids):
            m = ids == uid
            order = np.argsort(frames[m])
            ys = y_m[m][order]
            dys.append(float(ys[-1] - ys[0]))
        dys = np.array(dys)
        all_runs_dir[r] = {
            "mean_dy_m": round(float(dys.mean()), 3),
            "pct_negative_dy": round(float((dys < 0).mean() * 100), 2),
        }

    summary = {"ao240_plot_stats": traj_stats, "all_runs_y_displacement": all_runs_dir}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

