import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

SPEED = 1 # skipped frames per video frame
PLAYBACK_FPS = 30 # output video frame rate
FLASH_HOLD = 6 # min frames each flash stays visible
DPI = 120
MARKER_SIZE = 40

IN_DIR = r"C:\Users\Sam\Desktop\CODING\Fireflies\all"
OUT_DIR = r"C:\Users\Sam\Desktop\CODING\Fireflies\ff_videos"

VISUAL_WINDOW = SPEED * FLASH_HOLD

files = sorted(glob.glob(os.path.join(IN_DIR, "**", "*.csv"), recursive=True))
print(f"{len(files)} files to process")

for path in files:
    rel = os.path.relpath(path, IN_DIR)
    out_path = os.path.join(OUT_DIR, os.path.splitext(rel)[0] + ".mp4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # cols: 0=x, 1=y, 2=?, 3=start_frame, 4=traj_id, 5=flash_id
    df = pd.read_csv(path, header=None)
    if df.empty:
        print(f"  SKIP  {rel}  (empty)")
        continue

    flash_records = []
    for _, grp in df.groupby(df.iloc[:, 5], sort=False):
        grp = grp.sort_values(3).reset_index(drop=True)
        t_starts = grp.iloc[:, 3].values.astype(float)
        t_xs = grp.iloc[:, 0].values.astype(float)
        t_ys = grp.iloc[:, 1].values.astype(float)
        # flash visible from first traj point until VISUAL_WINDOW after last traj point
        flash_records.append((t_starts[0], t_starts[-1] + VISUAL_WINDOW, t_starts, t_xs, t_ys))

    xs = df.iloc[:, 0].values
    ys = df.iloc[:, 1].values

    f_min = int(min(r[0] for r in flash_records))
    f_max = int(max(r[1] for r in flash_records))
    data_frames = np.arange(f_min, f_max + 1, SPEED)
    n_video_frames = len(data_frames)

    x_pad = max((xs.max() - xs.min()) * 0.05, 0.5)
    y_pad = max((ys.max() - ys.min()) * 0.05, 0.5)
    xlim = (xs.min() - x_pad, xs.max() + x_pad)
    ylim = (ys.min() - y_pad, ys.max() + y_pad)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("#080808")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=0.95, bottom=0)

    title = ax.set_title(
        os.path.splitext(os.path.basename(path))[0],
        color="#666666", fontsize=8, pad=4
    )

    # off-screen dummy point
    sc_glow = ax.scatter([xlim[0] - 999], [ylim[0] - 999],
                         s=MARKER_SIZE * 6, c=[[1, 1, 1, 0]],
                         edgecolors="none", zorder=1)
    sc_core = ax.scatter([xlim[0] - 999], [ylim[0] - 999],
                         s=MARKER_SIZE,     c=[[1, 1, 1, 0]],
                         edgecolors="none", zorder=2)

    def update(i, flash_records=flash_records, data_frames=data_frames,
               xlim=xlim, ylim=ylim, VISUAL_WINDOW=VISUAL_WINDOW):
        t = data_frames[i]
        pts_x, pts_y, fades = [], [], []

        for flash_start, flash_vis_end, t_starts, t_xs, t_ys in flash_records:
            if t < flash_start or t > flash_vis_end:
                continue
            # current trajectory position: most recent point that has started
            idx = int(np.searchsorted(t_starts, t, side="right")) - 1
            if idx < 0:
                continue
            age = t - t_starts[idx]
            fades.append(float(np.clip(1.0 - age / VISUAL_WINDOW, 0, 1)))
            pts_x.append(t_xs[idx])
            pts_y.append(t_ys[idx])

        n = len(pts_x)
        if n:
            offsets = np.column_stack((pts_x, pts_y))
            fade = np.array(fades)
            glow_c = np.column_stack([np.ones(n), np.full(n, 0.95), np.full(n, 0.2), fade * 0.25])
            core_c = np.column_stack([np.ones(n), np.full(n, 0.95), np.full(n, 0.2), fade * 0.90])
        else:
            offsets = np.array([[xlim[0] - 999, ylim[0] - 999]])
            glow_c = np.array([[1, 1, 1, 0]])
            core_c = np.array([[1, 1, 1, 0]])

        sc_glow.set_offsets(offsets)
        sc_glow.set_facecolors(glow_c)
        sc_core.set_offsets(offsets)
        sc_core.set_facecolors(core_c)
        title.set_text(
            f"{os.path.splitext(os.path.basename(path))[0]}"
            f"   t={int(t)}   active={n}"
        )
        return sc_glow, sc_core, title

    ani = FuncAnimation(fig, update, frames=n_video_frames,
                        interval=1, blit=True, cache_frame_data=False)

    ani.save(out_path, writer="ffmpeg", fps=PLAYBACK_FPS, dpi=DPI,
             savefig_kwargs={"facecolor": "black"})
    plt.close(fig)
    print(f"  Saved  {out_path}")
