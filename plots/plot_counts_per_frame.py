"""
Counts-per-frame figures for JSON_Data files (no binning).
- 20250611_xyzt_view2.json  → Photinus frontalis observed flash data
                              First 1800 frames (~1 min at 30 fps) trimmed.
- flash_data*.json          → Random Poisson noise flash data

One figure per file, saved to JSON_Data/figures/.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

JSON_DIR = Path("C:/Users/Sam/Desktop/CODING/Fireflies/JSON_Data")
OUT_DIR  = JSON_DIR / "figures"
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         14,
    "axes.titlesize":    17,
    "axes.labelsize":    15,
    "xtick.labelsize":   13,
    "ytick.labelsize":   13,
    "axes.linewidth":    1.4,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "xtick.major.size":  5,
    "ytick.major.size":  5,
    "figure.dpi":        300,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
})

FPS             = 30
TRIM_FRAMES     = FPS * 60 
FRONTALIS_COLOR = "#E07B39"
POISSON_COLOR   = "#4A90C4"



def load_times(filepath: Path) -> np.ndarray:
    with open(filepath) as f:
        d = json.load(f)
    return np.array([pt[3] for pt in d["xyzt"]])


def raw_counts(times: np.ndarray):
    """Return (frames, counts) arrays — one entry per frame that has ≥1 flash."""
    c = Counter(int(t) for t in times)
    frames = np.array(sorted(c.keys()))
    counts = np.array([c[f] for f in frames])
    return frames, counts


def make_plot(frames, counts, title, color, out_path, x_label="Frame"):
    fig, ax = plt.subplots(figsize=(13, 4.5))

    ax.vlines(frames, 0, counts, color=color, linewidth=0.8, alpha=0.85)

    ax.set_title(title, fontsize=17, fontweight="bold", pad=10)
    ax.set_xlabel(x_label, labelpad=6)
    ax.set_ylabel("Flash Count", labelpad=6)

    ax.set_xlim(frames[0] - 50, frames[-1] + 50)
    ax.set_ylim(0, counts.max() * 1.12)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#cccccc", zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")



frontalis_times = load_times(JSON_DIR / "20250611_xyzt_view2.json")
t_start         = frontalis_times.min() + TRIM_FRAMES # trim first 1 min
frontalis_times = frontalis_times[frontalis_times >= t_start]

frames_f, counts_f = raw_counts(frontalis_times)

make_plot(
    frames_f, counts_f,
    title     = "Photinus Frontalis Observed Flash Data",
    color     = FRONTALIS_COLOR,
    out_path  = OUT_DIR / "frontalis_counts_per_frame.png",
)


for fp in sorted(JSON_DIR.glob("flash_data*.json")):
    times = load_times(fp)
    frames_p, counts_p = raw_counts(times)

    suffix = fp.stem.replace("flash_data", "")
    out_name = f"poisson_counts_per_frame{suffix}.png"

    make_plot(
        frames_p, counts_p,
        title    = "Poisson Noise Flash Data",
        color    = POISSON_COLOR,
        out_path = OUT_DIR / out_name,
    )


poisson1_times          = load_times(JSON_DIR / "flash_data.json")
frames_p1, counts_p1    = raw_counts(poisson1_times)

frontalis_filtered      = frontalis_times[(frontalis_times >= 5000) & (frontalis_times <= 10000)]
frames_f_filt, counts_f_filt = raw_counts(frontalis_filtered)

fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(16, 8))
fig.subplots_adjust(hspace=0.50)

for ax, frames, counts, color, title, xlim in [
    (ax_top, frames_p1,     counts_p1,     POISSON_COLOR,   "Poisson Noise Flash Data",                    (frames_p1[0] - 50,  frames_p1[-1] + 50)),
    (ax_bot, frames_f_filt, counts_f_filt, FRONTALIS_COLOR, "Photinus Frontalis Observed Flash Data",       (5000, 10000)),
]:
    ax.vlines(frames, 0, counts, color=color, linewidth=0.8, alpha=0.85)
    ax.set_title(title, fontsize=17, fontweight="bold", pad=10)
    ax.set_xlabel("Frame", labelpad=6)
    ax.set_ylabel("Flash Count", labelpad=6)
    ax.set_xlim(xlim)
    ax.set_ylim(0, counts.max() * 1.12)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#cccccc", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

out_stacked = OUT_DIR / "stacked_poisson1_frontalis.png"
fig.savefig(out_stacked)
plt.close(fig)
print(f"Saved: {out_stacked}")

print("\nDone. All figures saved to:", OUT_DIR)
