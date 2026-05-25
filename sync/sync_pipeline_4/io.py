import numpy as np
import pandas as pd

FRAME_MIN = 0
FRAME_MAX = np.inf


def _detect_frame_interval(t_seconds):
    t_sorted = np.sort(t_seconds)
    diffs = np.diff(t_sorted)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        raise ValueError("Cannot detect frame interval: no positive time differences found.")
    return float(np.min(diffs))


def load_csv_xyztjk(file_path):
    data = np.loadtxt(file_path, delimiter=',')
    xy        = data[:, :2]
    t_seconds = data[:, 3]

    frame_interval = _detect_frame_interval(t_seconds)
    t_frames = np.round(t_seconds / frame_interval).astype(int)

    # Load trajectory ID ('j') if columns exist (xyztkj: col4=k, col5=j)
    j = None
    if data.shape[1] >= 6:
        k_col = data[:, 4].astype(int)
        j_col = data[:, 5].astype(int)
        # j should have fewer unique values (trajectory) than k (individual flash)
        if len(np.unique(j_col)) > len(np.unique(k_col)):
            j_col, k_col = k_col, j_col
        j = j_col

    return xy, t_frames, frame_interval, j


def csv_to_detection_df(file_path, frame_min=None, frame_max=None):
    if frame_min is None:
        frame_min = FRAME_MIN
    if frame_max is None:
        frame_max = FRAME_MAX

    xy, t, frame_interval, j = load_csv_xyztjk(file_path)

    mask = (t > frame_min) & (t <= frame_max)
    xy_f = xy[mask]
    t_f  = t[mask]

    cols = {'x': xy_f[:, 0], 'y': xy_f[:, 1], 't': t_f}
    if j is not None:
        cols['j'] = j[mask]
    df = pd.DataFrame(cols)
    return df, xy_f, t_f, frame_interval
