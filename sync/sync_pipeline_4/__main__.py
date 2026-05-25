
import json
import numpy as np
import pandas as pd

from .config import N_VALUES, MIN_EVENTS_PER_CELL, MONTE_CARLO_SIMS
from .config import EVENT_MAX_DIST, EVENT_MAX_MISSED_FRAMES
from .events import (extract_flash_events, extract_flash_events_from_xyztkj,
                     filter_and_clean_events)
from .grid import compute_grid_synchrony
from .visualization import save_count_plots, plot_heatmaps
from .io import csv_to_detection_df

FILE_PATH = r'./ff/xyztkj_2711ip.csv'
CSV       = FILE_PATH.endswith('.csv')
FRAME_MIN = 0
FRAME_MAX = np.inf

print("=" * 60)
print("FIREFLY SPATIAL SYNCHRONY — GRID ANALYSIS  (algo 4)")
print("=" * 60)
print(f"\nFile : {FILE_PATH}")

# Load ─
if not CSV:
    with open(FILE_PATH, 'r') as f:
        raw = json.load(f)
    xyzt = np.array(raw['xyzt'], dtype=float)
    xy   = xyzt[:, :2]
    t    = np.round(xyzt[:, 3]).astype(int)
    print(f"Total detections loaded : {len(xyzt)}")
    print(f"Frame range (raw): [{t.min()}, {t.max()}]")

    mask = (t > FRAME_MIN) & (t <= FRAME_MAX)
    xy_f = xy[mask]
    t_f  = t[mask]
    print(f"Detections after frame filter ({FRAME_MIN}–{FRAME_MAX}): {mask.sum()}")

    if mask.sum() == 0:
        raise RuntimeError("No detections remain after filtering.")

else:
    df, xy_f, t_f, frame_interval = csv_to_detection_df(FILE_PATH, FRAME_MIN, FRAME_MAX)
    print(f"Total detections loaded : {len(df)}")
    print(f"Frame range (after filter): [{t_f.min()}, {t_f.max()}]")
    print(f"Detected frame interval: {frame_interval:.3f} seconds")

    if len(df) == 0:
        raise RuntimeError("No detections remain after filtering.")

# For JSON path, build df here (CSV path already has df with 'j' if available)
if not CSV:
    df = pd.DataFrame({'x': xy_f[:, 0], 'y': xy_f[:, 1], 't': t_f})

# Extract flash events
if 'j' in df.columns:
    print("\nTrajectory data found — using trajectory-based event extraction …")
    events = extract_flash_events_from_xyztkj(df)
else:
    print(f"\nNo trajectory column — using proximity-based extraction "
          f"(max_dist={EVENT_MAX_DIST}m, max_missed_frames={EVENT_MAX_MISSED_FRAMES}) …")
    events = extract_flash_events(df, max_dist=EVENT_MAX_DIST,
                                  max_missed_frames=EVENT_MAX_MISSED_FRAMES)
print(f"Flash events found : {len(events)}")

# Filter and clean events
print("Filtering and cleaning events …")
events = filter_and_clean_events(events)
durations = [e.duration for e in events]
print(f"Events after filtering : {len(events)}")
if events:
    print(f"Event duration — mean: {np.mean(durations):.1f} fr  "
          f"max: {np.max(durations)} fr  median: {np.median(durations):.0f} fr")

# Spatial extent
x_range = (float(xy_f[:, 0].min()), float(xy_f[:, 0].max()))
y_range = (float(xy_f[:, 1].min()), float(xy_f[:, 1].max()))
print(f"\nSpatial X range : {x_range[0]:.3f} – {x_range[1]:.3f} m")
print(f"Spatial Y range : {y_range[0]:.3f} – {y_range[1]:.3f} m")

# Time window parameters
t_window_start = int(t_f.min())
n_frames       = int(t_f.max() - t_f.min()) + 1
print(f"Window: frame {t_window_start} → {t_window_start + n_frames - 1}  "
      f"({n_frames} frames)")
print(f"Monte Carlo sims : {MONTE_CARLO_SIMS}")

# Main
grids = {}

for N in N_VALUES:
    n_cells = max(1, 2 ** (N - 1))
    print(f"  N={N}  ({n_cells:2d}×{n_cells:<2d}) … ", end='', flush=True)
    grid = compute_grid_synchrony(
        events, N, t_window_start, n_frames,
        MIN_EVENTS_PER_CELL, MONTE_CARLO_SIMS, x_range, y_range
    )
    grids[N] = grid
    evaluated   = int(np.sum(~np.isnan(grid)))
    total_cells = n_cells * n_cells
    print(f"evaluated {evaluated}/{total_cells} cells")

    save_count_plots(
        events, grid, N, t_window_start, n_frames,
        x_range, y_range, root_dir='Countplots'
    )

# Plot
print("\nGenerating heatmap …")
plot_heatmaps(
    grids, N_VALUES, x_range, y_range,
    output_path='sync_heatmap.png',
    show_plot=True
)

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
