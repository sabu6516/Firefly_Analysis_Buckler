import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from sync_pipeline_4 import (
    extract_flash_events,
    extract_flash_events_from_xyztkj,
    filter_and_clean_events,
    compute_grid_synchrony,
    save_count_plots,
    plot_heatmaps,
    _detect_frame_interval,
    EVENT_MAX_DIST,
    EVENT_MAX_MISSED_FRAMES,
    MIN_EVENTS_PER_CELL,
    MONTE_CARLO_SIMS,
    N_VALUES,
)

# Batch configuration
OUTPUT_ROOT         = 'batch_output'
FIRST_MINUTE_SECS   = 60.0 # drop all detections before this timestamp
COOCCURRENCE_GAP    = 2  # if max_count - second_max_count >= this → artifact

SPECIES_NAMES = {
    'bw': 'Bicellonycha wickershamorum',
    'ic': 'Photinus carolinus',
    'ul': 'Photuris lucicrescens',
    'ug': 'Photinus greeni',
    'ig': 'Photinus greeni',
    'ub': 'Photuris bethaniensis',
    'ik': 'Photinus knulli',
    'uf': 'Photuris frontalis',
    'io': 'Photinus obscurellus',
    'im': 'Photinus marginellus',
    'ip': 'Photinus pyralis',
    'ur': 'Photuris forresti',
    'ya': 'Pyractomena angulata',
}

def load_csv_readonly(csv_path):
    """
    Load a xyztjk field CSV
    """
    data = np.loadtxt(csv_path, delimiter=',')
    xy = data[:, :2]
    t_seconds = data[:, 3]
    j = None
    if data.shape[1] >= 6:
        k_col = data[:, 4].astype(int)
        j_col = data[:, 5].astype(int)
        if len(np.unique(j_col)) > len(np.unique(k_col)):
            j_col, k_col = k_col, j_col
        j = j_col
    return xy, t_seconds, j


# Pre-processing

def filter_cooccurrence_artifacts(df, gap=COOCCURRENCE_GAP):
    """
    Remove frames whose per-frame detection count (co-occurrence) is an outlier.
    """
    df_clean  = df.copy()
    n_removed = 0

    while True:
        counts_per_frame = df_clean.groupby('t').size()
        unique_counts    = np.sort(counts_per_frame.unique())[::-1]  # descending

        if len(unique_counts) < 2:
            break

        top1, top2 = unique_counts[0], unique_counts[1]

        if (top1 - top2) >= gap:
            bad_frames = counts_per_frame[counts_per_frame == top1].index
            before     = len(df_clean)
            df_clean   = df_clean[~df_clean['t'].isin(bad_frames)]
            n_removed += before - len(df_clean)
        else:
            break

    return df_clean.reset_index(drop=True), n_removed


# Per-file pipeline

def process_csv(csv_path, out_dir):
    """
    Full pipeline for a single field CSV.

    Parameters
    ----------
    csv_path : str  absolute path to the CSV (never modified)
    out_dir  : str  output directory for this file's plots
    """
    label = os.path.basename(os.path.dirname(csv_path))
    print(f"\n{'─'*60}")
    print(f"  Site : {label}")
    print(f"  File : {csv_path}")

    # Load
    xy, t_seconds, j = load_csv_readonly(csv_path)
    print(f"  Detections loaded     : {len(t_seconds)}")

    # Initial trim
    mask_trim = t_seconds >= FIRST_MINUTE_SECS
    xy, t_seconds = xy[mask_trim], t_seconds[mask_trim]
    if j is not None:
        j = j[mask_trim]
    print(f"  After first-min trim  : {len(t_seconds)}  "
          f"(t >= {FIRST_MINUTE_SECS:.0f} s)")

    if len(t_seconds) == 0:
        print("  !! No detections remain after first-minute trim - skipping.")
        return

    # Convert seconds -> integer frame numbers
    frame_interval = _detect_frame_interval(t_seconds)
    t_frames       = np.round(t_seconds / frame_interval).astype(int)
    print(f"  Frame interval        : {frame_interval:.4f} s")
    print(f"  Frame range           : [{t_frames.min()}, {t_frames.max()}]")

    # Build detection DataFrame
    cols = {'x': xy[:, 0], 'y': xy[:, 1], 't': t_frames}
    if j is not None:
        cols['j'] = j
    df = pd.DataFrame(cols)

    # Co-occurrence artifact filter
    df, n_removed = filter_cooccurrence_artifacts(df, COOCCURRENCE_GAP)
    print(f"  Artifact filter       : removed {n_removed} detections  "
          f"(gap threshold = {COOCCURRENCE_GAP})")
    print(f"  Detections remaining  : {len(df)}")

    if len(df) == 0:
        print("  !! No detections remain after artifact filter - skipping.")
        return

    xy_f = df[['x', 'y']].values
    t_f  = df['t'].values

    # ─ Extract flash events
    if 'j' in df.columns:
        print("  Trajectory data found — using trajectory-based event extraction …")
        events = extract_flash_events_from_xyztkj(df)
    else:
        print("  Extracting flash events (proximity-based)")
        events = extract_flash_events(df, max_dist=EVENT_MAX_DIST,
                                      max_missed_frames=EVENT_MAX_MISSED_FRAMES)
    print(f"  Flash events found    : {len(events)}")

    # Filter and clean events
    print("  Filtering and cleaning events")
    events    = filter_and_clean_events(events)
    durations = [e.duration for e in events]
    print(f"  Events after filtering: {len(events)}")
    if events:
        print(f"  Duration (mean/max)   : {np.mean(durations):.1f} / {np.max(durations)} fr")

    if not events:
        print("  !! No events remain after filtering - skipping.")
        return

    # Spatial + temporal extents
    x_range        = (float(xy_f[:, 0].min()), float(xy_f[:, 0].max()))
    y_range        = (float(xy_f[:, 1].min()), float(xy_f[:, 1].max()))
    t_window_start = int(t_f.min())
    n_frames       = int(t_f.max() - t_f.min()) + 1
    print(f"  X range               : {x_range[0]:.3f} - {x_range[1]:.3f} m")
    print(f"  Y range               : {y_range[0]:.3f} - {y_range[1]:.3f} m")
    print(f"  Window                : {t_window_start} -> {t_window_start + n_frames - 1}"
          f"  ({n_frames} frames)")

    # Grid analysis
    os.makedirs(out_dir, exist_ok=True)
    countplot_root = os.path.join(out_dir, 'Countplots')
    grids = {}

    for N in N_VALUES:
        n_cells = max(1, 2 ** (N - 1))
        print(f"  N={N}  ({n_cells}x{n_cells}) … ", end='', flush=True)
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
            x_range, y_range, root_dir=countplot_root
        )

    #Heatmaps
    heatmap_path  = os.path.join(out_dir, 'sync_heatmap.png')
    species_code  = os.path.basename(out_dir)[-2:]
    species_label = SPECIES_NAMES.get(species_code, species_code)
    plot_heatmaps(
        grids, N_VALUES, x_range, y_range,
        output_path=heatmap_path,
        show_plot=False,
        label=species_label,
    )
    print(f"  Heatmap saved → {heatmap_path}")

    # save sync values
    rows = []
    for N, grid in grids.items():
        n_cells = grid.shape[0]
        for r in range(n_cells):
            for c in range(n_cells):
                rows.append({'N': N, 'row': r, 'col': c, 'p_value': grid[r, c]})
    sync_df = pd.DataFrame(rows)
    sync_path = os.path.join(out_dir, 'sync_values.csv')
    sync_df.to_csv(sync_path, index=False)
    print(f"  Sync values saved → {sync_path}")


def find_site_csvs(main_dir):
    """
    Find CSVs in nested subdirs
    """
    all_csvs = sorted(glob.glob(os.path.join(main_dir, '**', '*.csv'), recursive=True))

    seen = {}
    results = []
    for csv_path in all_csvs:
        stem = os.path.splitext(os.path.basename(csv_path))[0]
        if stem in seen:
            rel = os.path.relpath(csv_path, main_dir)
            stem = os.path.splitext(rel)[0].replace(os.sep, '_')
        seen[stem] = True
        results.append((stem, csv_path))

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Batch sync_algo4 analysis over a directory of field CSVs.'
    )
    parser.add_argument(
        'main_dir',
        help='Root directory whose subdirectories each contain one field CSV.'
    )
    parser.add_argument(
        '--output', default=OUTPUT_ROOT,
        help=f'Output root directory (default: {OUTPUT_ROOT})'
    )
    parser.add_argument(
        '--first-minute', type=float, default=FIRST_MINUTE_SECS,
        help=f'Seconds to trim from the start (default: {FIRST_MINUTE_SECS})'
    )
    parser.add_argument(
        '--cooccurrence-gap', type=int, default=COOCCURRENCE_GAP,
        help=f'Artifact filter gap threshold (default: {COOCCURRENCE_GAP})'
    )
    args = parser.parse_args()

    main_dir = os.path.abspath(args.main_dir)
    if not os.path.isdir(main_dir):
        print(f"Error: '{main_dir}' is not a valid directory.")
        sys.exit(1)

    print("=" * 60)
    print("BATCH FIREFLY SYNCHRONY — sync_algo4")
    print("=" * 60)
    print(f"Input root   : {main_dir}")
    print(f"Output root  : {os.path.abspath(args.output)}")
    print(f"First-min cut: {args.first_minute} s")
    print(f"Cooc. gap    : {args.cooccurrence_gap}")

    site_csvs = find_site_csvs(main_dir)
    if not site_csvs:
        print("\nNo CSVs found. Check that your directory structure is:")
        print("  <main_dir>/<site_subdir>/<file>.csv")
        sys.exit(1)

    print(f"\nFound {len(site_csvs)} site(s) to process.")

    for site_name, csv_path in site_csvs:
        out_dir = os.path.join(args.output, site_name)
        try:
            process_csv(csv_path, out_dir)
        except Exception as exc:
            print(f"\n  !! ERROR processing {site_name}: {exc}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("BATCH COMPLETE")
    print(f"Results in: {os.path.abspath(args.output)}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
