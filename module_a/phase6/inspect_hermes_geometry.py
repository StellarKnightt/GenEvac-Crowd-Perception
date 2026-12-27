"""Phase 6: HERMES physical geometry and trajectory visualization (read-only)."""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
HERMES_DIR = ROOT_DIR / "data" / "raw" / "HERMES_Bottleneck"
META_PATH = HERMES_DIR / "metadata" / "2009bottleneck_metadata.json"
TXT_DIR = HERMES_DIR / "trajectories" / "2009bottleneck_trajectories_txt"
OUT_DIR = ROOT_DIR / "runs" / "module_a" / "phase6" / "hermes_geometry_inspection"


def parse_wkt_polygon(wkt: str):
    """Parse WKT POLYGON ((outer), (hole1), ...) into list of (N, 2) float arrays."""
    rings_raw = re.findall(r"\(([^()]+)\)", wkt)
    rings = []
    for ring_str in rings_raw:
        pts = []
        for pair in ring_str.strip().split(","):
            x_s, y_s = pair.strip().split()
            pts.append([float(x_s), float(y_s)])
        rings.append(np.array(pts, dtype=np.float64))
    return rings


def polygon_area(pts: np.ndarray) -> float:
    """Compute unsigned area of a closed 2D polygon via shoelace formula."""
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def analyze_run_geometry(run_meta: dict):
    """Extract outer boundary, wall holes, clear area, and bottleneck gap."""
    rings = parse_wkt_polygon(run_meta["wkt_geometry"])
    outer = rings[0]
    holes = rings[1:]
    outer_area = polygon_area(outer)
    hole_areas = [polygon_area(h) for h in holes]
    clear_area = outer_area - sum(hole_areas)

    # Identify left vs right wall by mean X
    holes_sorted = sorted(holes, key=lambda h: h[:, 0].mean())
    left_wall, right_wall = holes_sorted[0], holes_sorted[1]
    gap_x_min = float(left_wall[:, 0].max())
    gap_x_max = float(right_wall[:, 0].min())
    gap_width = gap_x_max - gap_x_min
    gap_center_x = 0.5 * (gap_x_min + gap_x_max)

    return {
        "run_name": run_meta["run_name"],
        "b_exit_m": float(run_meta["parameter"]["b_Exit [m]"]),
        "outer_bounds": {
            "x_min": float(outer[:, 0].min()),
            "x_max": float(outer[:, 0].max()),
            "y_min": float(outer[:, 1].min()),
            "y_max": float(outer[:, 1].max()),
        },
        "outer_area_m2": outer_area,
        "left_wall": {
            "x_min": float(left_wall[:, 0].min()),
            "x_max": float(left_wall[:, 0].max()),
            "y_min": float(left_wall[:, 1].min()),
            "y_max": float(left_wall[:, 1].max()),
            "area_m2": polygon_area(left_wall),
        },
        "right_wall": {
            "x_min": float(right_wall[:, 0].min()),
            "x_max": float(right_wall[:, 0].max()),
            "y_min": float(right_wall[:, 1].min()),
            "y_max": float(right_wall[:, 1].max()),
            "area_m2": polygon_area(right_wall),
        },
        "clear_area_m2": clear_area,
        "gap_x_min": gap_x_min,
        "gap_x_max": gap_x_max,
        "gap_width_m": gap_width,
        "gap_center_x_m": gap_center_x,
        "rings": rings,
    }


def compute_roi_occupancy(arr: np.ndarray, geom: dict):
    """Compute tracked pedestrian counts in candidate ROIs from TXT trajectories."""
    frames = arr[:, 1].astype(int)
    x_m = arr[:, 2] / 100.0
    y_m = arr[:, 3] / 100.0

    # Tracked bounding box across the run
    x_roi_min, x_roi_max = -2.0, 3.8  # covers ~tracked corridor width (5.8 m)
    rois = {
        "upstream_roi": {
            "x_range_m": [x_roi_min, x_roi_max],
            "y_range_m": [0.5, 4.5],
            "area_m2": (x_roi_max - x_roi_min) * (4.5 - 0.5),
        },
        "throat_roi": {
            "x_range_m": [geom["gap_x_min"], geom["gap_x_max"]],
            "y_range_m": [-0.5, 0.5],
            "area_m2": geom["gap_width_m"] * 1.0,
        },
        "downstream_roi": {
            "x_range_m": [x_roi_min, x_roi_max],
            "y_range_m": [-4.5, -0.5],
            "area_m2": (x_roi_max - x_roi_min) * (-0.5 - (-4.5)),
        },
    }

    u_frames = np.unique(frames)
    results = {}
    for name, spec in rois.items():
        xmin, xmax = spec["x_range_m"]
        ymin, ymax = spec["y_range_m"]
        mask = (x_m >= xmin) & (x_m <= xmax) & (y_m >= ymin) & (y_m <= ymax)
        # Count per frame
        counts = np.bincount(frames[mask], minlength=int(u_frames.max()) + 1)[u_frames]
        active_counts = counts[counts > 0]
        results[name] = {
            **spec,
            "mean_tracked_count_all_frames": round(float(counts.mean()), 2),
            "mean_tracked_count_active_frames": round(float(active_counts.mean()) if len(active_counts) else 0.0, 2),
            "max_tracked_count": int(counts.max()),
            "max_tracked_density_p_m2": round(float(counts.max() / spec["area_m2"]), 3),
        }
    return results


def plot_ao240_detail(geom: dict, arr: np.ndarray, out_path: Path):
    """Plot scaled equal-aspect geometry + representative trajectories for ao-240-400."""
    fig, ax = plt.subplots(figsize=(8, 11))
    outer = geom["rings"][0]
    holes = geom["rings"][1:]

    ax.add_patch(MplPolygon(outer, closed=True, facecolor="#f7f7f7", edgecolor="black", linewidth=1.8, label="Experimental floor boundary (WKT)"))
    for i, h in enumerate(holes):
        ax.add_patch(MplPolygon(h, closed=True, facecolor="#7f7f7f", edgecolor="black", linewidth=1.2, hatch="//", alpha=0.75, label="Bottleneck walls (WKT)" if i == 0 else None))

    # Candidate ROIs (dashed visual reference only)
    ax.add_patch(Rectangle((-2.0, 0.5), 5.8, 4.0, fill=False, edgecolor="#1f77b4", linestyle="--", linewidth=1.3, label="Candidate Upstream ROI (23.2 m²)"))
    ax.add_patch(Rectangle((geom["gap_x_min"], -0.5), geom["gap_width_m"], 1.0, fill=False, edgecolor="#d62728", linestyle="--", linewidth=1.5, label=f"Candidate Throat ROI ({geom['gap_width_m']:.1f} m²)"))
    ax.add_patch(Rectangle((-2.0, -4.5), 5.8, 4.0, fill=False, edgecolor="#2ca02c", linestyle="--", linewidth=1.3, label="Candidate Downstream ROI (23.2 m²)"))

    # Representative trajectories
    ids = arr[:, 0].astype(int)
    frames = arr[:, 1].astype(int)
    x_m, y_m = arr[:, 2] / 100.0, arr[:, 3] / 100.0
    long_tracks = []
    for uid in np.unique(ids):
        m = ids == uid
        order = np.argsort(frames[m])
        xs, ys = x_m[m][order], y_m[m][order]
        if len(xs) >= 250:
            long_tracks.append((uid, xs, ys))
    step = max(1, len(long_tracks) // 10)
    for idx, (uid, xs, ys) in enumerate(long_tracks[:step * 10:step][:10]):
        ax.plot(xs, ys, linewidth=1.2, alpha=0.8)
        ax.scatter(xs[0], ys[0], s=22, marker="o", color="black", zorder=5)
        ax.scatter(xs[-1], ys[-1], s=30, marker="^", color="black", zorder=5)

    # Movement direction arrows (+Y -> -Y)
    for x_arr in [-4.5, 5.0]:
        ax.annotate("", xy=(x_arr, -3.5), xytext=(x_arr, 3.5), arrowprops=dict(arrowstyle="->", lw=2.2, color="#b22222"))
        ax.text(x_arr, 4.0, "+Y → -Y\nFlow", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#b22222")

    ax.text(-5.6, 8.8, "UPSTREAM\n(Y > +0.5 m)", fontsize=10, fontweight="bold", color="#1f77b4")
    ax.text(-5.6, 0.0, "THROAT\n(-0.5 ≤ Y ≤ +0.5 m)", fontsize=9, fontweight="bold", color="#d62728", va="center")
    ax.text(-5.6, -7.2, "DOWNSTREAM\n(Y < -0.5 m)", fontsize=10, fontweight="bold", color="#2ca02c")

    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-8.5, 10.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (metres)")
    ax.set_ylabel("Y (metres)")
    ax.set_title("HERMES ao-240-400: Scaled Physical Geometry (WKT) & Representative Trajectories")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_all_runs_comparison(geoms: list[dict], arrays: dict[str, np.ndarray], out_path: Path):
    """Plot scaled equal-aspect geometry comparison across all 5 runs."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 6.5), sharex=True, sharey=True)
    for ax, g in zip(axes, geoms):
        r = g["run_name"]
        arr = arrays[r]
        outer = g["rings"][0]
        holes = g["rings"][1:]
        ax.add_patch(MplPolygon(outer, closed=True, facecolor="#f7f7f7", edgecolor="black", linewidth=1.2))
        for h in holes:
            ax.add_patch(MplPolygon(h, closed=True, facecolor="#7f7f7f", edgecolor="black", linewidth=1.0, hatch="//", alpha=0.8))

        # Subsample points to show actual tracked spatial envelope
        x_m, y_m = arr[::15, 2] / 100.0, arr[::15, 3] / 100.0
        ax.scatter(x_m, y_m, s=1.5, alpha=0.25, color="#1f77b4")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-6.3, 6.3)
        ax.set_ylim(-8.3, 10.3)
        ax.set_title(f"{r}\nb_Exit={g['gap_width_m']:.1f} m\ncenter X={g['gap_center_x_m']:.1f} m", fontsize=10)
        ax.set_xlabel("X (m)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Y (m)")
    fig.suptitle("HERMES Bottleneck: Physical Geometry & Tracked Spatial Envelope Across All 5 Runs", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    geoms = [analyze_run_geometry(r) for r in meta["experiment"]["run"]]
    arrays = {}
    summary = []
    for g in geoms:
        r = g["run_name"]
        arr = np.loadtxt(TXT_DIR / f"{r}.txt")
        arrays[r] = arr
        rois = compute_roi_occupancy(arr, g)
        summary.append({
            k: v for k, v in g.items() if k != "rings"
        } | {"candidate_rois": rois})

    plot_ao240_detail(geoms[0], arrays["ao-240-400"], OUT_DIR / "ao240_geometry_and_trajectories.png")
    plot_all_runs_comparison(geoms, arrays, OUT_DIR / "all_runs_geometry_comparison.png")

    with open(OUT_DIR / "geometry_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

