"""
convert_to_events.py
"""

import os
import glob
import sys
import traceback
import numpy as np
import pandas as pd

from sync_algo3 import (
    _detect_frame_interval,
    extract_flash_events,
    EVENT_MAX_DIST,
    EVENT_MAX_MISSED_FRAMES,
)

IN_DIR  = r"C:\Users\Sam\Desktop\CODING\Fireflies\ff_data_cleaned"
OUT_DIR = r"C:\Users\Sam\Desktop\CODING\Fireflies\ff_events"

files = sorted(glob.glob(os.path.join(IN_DIR, "**", "*.csv"), recursive=True))
if not files:
    sys.exit("No CSVs found in " + IN_DIR)

ok, skipped, failed = 0, 0, 0

for path in files:
    rel = os.path.relpath(path, IN_DIR)
    try:
        data = np.loadtxt(path, delimiter=',')

        if data.ndim == 1:
            data = data.reshape(1, -1)

        if data.shape[1] < 4:
            print(f"  SKIP  {rel}  (only {data.shape[1]} columns)")
            skipped += 1
            continue

        xy        = data[:, :2]
        t_seconds = data[:, 3]

        frame_interval = _detect_frame_interval(t_seconds)
        t_frames       = np.round(t_seconds / frame_interval).astype(int)

        df = pd.DataFrame({'x': xy[:, 0], 'y': xy[:, 1], 't': t_frames})

        events = extract_flash_events(
            df,
            max_dist=EVENT_MAX_DIST,
            max_missed_frames=EVENT_MAX_MISSED_FRAMES,
        )

        if not events:
            print(f"  SKIP  {rel}  (0 events extracted)")
            skipped += 1
            continue

        rows = [{
            'start_frame':   e.startTime,
            'duration':      e.duration,
            'mean_x':        round(e.mean_x, 6),
            'mean_y':        round(e.mean_y, 6),
            'n_detections':  len(e.rawData),
        } for e in events]

        out_path = os.path.join(OUT_DIR, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        pd.DataFrame(rows).to_csv(out_path, index=False)

        print(f"  OK    {rel}  "
              f"({len(df):>5} detections -> {len(events):>4} events, "
              f"interval={frame_interval:.4f}s)")
        ok += 1

    except Exception as e:
        print(f"  FAIL  {rel}  — {e}")
        traceback.print_exc()
        failed += 1

