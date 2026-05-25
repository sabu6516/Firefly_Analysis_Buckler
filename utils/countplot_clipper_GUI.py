"""
clipper.py — Manual clipping tool for ff_events CSVs.
Plots events/frame; drag the range slider to clip.

Keyboard:  Enter=Save&Next   Right=Skip   Left=Prev   Q=Quit
"""

import os
import glob
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from matplotlib.widgets import RangeSlider, Button

MAX_PLOT_PTS = 2000   # downsample to this many x-points for rendering

BASE_DIR = r"C:\Users\Sam\Desktop\CODING\Fireflies\ff_data_cleaned"

files = sorted(glob.glob(os.path.join(BASE_DIR, "**", "*.csv"), recursive=True))
if not files:
    sys.exit("No CSV files found in " + BASE_DIR)

state = {
    "idx": 0, "df": None,
    "lo": 0, "hi": 1,
    "f_min": 0, "f_max": 1,
    "bg": None,
    "headerless": False,
}


def rel(path):
    return os.path.relpath(path, BASE_DIR)


# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 6), facecolor="#111122")
fig.canvas.manager.set_window_title("Firefly Clipper")

gs = gridspec.GridSpec(3, 1, figure=fig,
                       left=0.07, right=0.80,
                       top=0.88, bottom=0.08,
                       hspace=0.5)
ax_main   = fig.add_subplot(gs[0:2])
ax_slider = fig.add_subplot(gs[2])

for a in (ax_main, ax_slider):
    a.set_facecolor("#0d0d1f")
    for sp in a.spines.values():
        sp.set_edgecolor("#333355")
    a.tick_params(colors="#888899", labelsize=7)

btn_save   = Button(fig.add_axes([0.83, 0.72, 0.14, 0.10]), "Save & Next", color="#2a7a6a", hovercolor="#1e5e50")
btn_skip   = Button(fig.add_axes([0.83, 0.58, 0.14, 0.10]), "Skip",        color="#2a4a7a", hovercolor="#1e3860")
btn_prev   = Button(fig.add_axes([0.83, 0.44, 0.14, 0.10]), "Prev",        color="#444466", hovercolor="#333355")
btn_delete = Button(fig.add_axes([0.83, 0.30, 0.14, 0.10]), "Delete",      color="#7a3a1a", hovercolor="#5e2a10")
btn_quit   = Button(fig.add_axes([0.83, 0.08, 0.14, 0.10]), "Quit",        color="#7a2a3a", hovercolor="#5e1e2c")
for b in (btn_save, btn_skip, btn_prev, btn_delete, btn_quit):
    b.label.set_color("white")
    b.label.set_fontsize(9)

# Pre-create shade patches (updated in-place — no remove/add overhead)
_xform = ax_main.get_xaxis_transform()   # x=data, y=axes [0,1]
shade_lo = Rectangle((0, 0), 0, 1, transform=_xform,
                      color="#ff3333", alpha=0.28, zorder=3, animated=True)
shade_hi = Rectangle((0, 0), 0, 1, transform=_xform,
                      color="#ff3333", alpha=0.28, zorder=3, animated=True)
ax_main.add_patch(shade_lo)
ax_main.add_patch(shade_hi)

slider_ref = [None]


def _update_shade_geom(lo, hi):
    f_min, f_max = state["f_min"], state["f_max"]
    shade_lo.set_x(f_min)
    shade_lo.set_width(max(0, lo - f_min))
    shade_hi.set_x(hi)
    shade_hi.set_width(max(0, f_max - hi))


def on_slider(val):
    lo, hi = val
    state["lo"], state["hi"] = lo, hi
    _update_shade_geom(lo, hi)
    # Blit: restore static background, draw only the two shade patches
    if state["bg"] is not None:
        fig.canvas.restore_region(state["bg"])
        ax_main.draw_artist(shade_lo)
        ax_main.draw_artist(shade_hi)
        fig.canvas.blit(ax_main.bbox)


def _load_csv(path):
    """
    Load a CSV and ensure a 'start_frame' int column exists.
    Handles both named-column event CSVs and headerless xyztkj detection CSVs.
    Returns (df, headerless) where headerless=True means start_frame was synthetic.
    """
    df = pd.read_csv(path)
    if "start_frame" in df.columns:
        return df, False

    # Headerless xyztkj: columns x y z t k j
    df = pd.read_csv(path, header=None, names=["x", "y", "z", "t", "k", "j"])
    t = df["t"].values
    diffs = np.diff(np.sort(t))
    diffs = diffs[diffs > 0]
    interval = float(np.min(diffs)) if len(diffs) else 1.0
    df["start_frame"] = np.round(t / interval).astype(int)
    return df, True


def draw_file():
    idx  = state["idx"]
    path = files[idx]
    df, headerless = _load_csv(path)
    state["df"]         = df
    state["headerless"] = headerless

    eps = df.groupby("start_frame").size()
    f_min = int(eps.index.min())
    f_max = int(eps.index.max())
    eps = eps.reindex(pd.RangeIndex(f_min, f_max + 1), fill_value=0)

    state.update(lo=f_min, hi=f_max, f_min=f_min, f_max=f_max)

    # Downsample for rendering
    if len(eps) > MAX_PLOT_PTS:
        factor = max(1, len(eps) // MAX_PLOT_PTS)
        eps_plot = eps.iloc[::factor]
    else:
        eps_plot = eps

    # ── Main plot ─────────────────────────────────────────────────────────────
    ax_main.cla()
    ax_main.set_facecolor("#0d0d1f")
    for sp in ax_main.spines.values():
        sp.set_edgecolor("#333355")
    ax_main.tick_params(colors="#888899", labelsize=7)

    ax_main.fill_between(eps_plot.index, eps_plot.values, step="mid",
                         color="#4fc3f7", alpha=0.7, linewidth=0)
    ax_main.step(eps_plot.index, eps_plot.values, where="mid",
                 color="#4fc3f7", lw=0.8)
    ax_main.set_xlim(f_min, f_max)
    ax_main.set_ylim(-0.1, eps.max() + 0.5)
    ax_main.set_xlabel("Frame #", color="#888899", fontsize=8)
    ax_main.set_ylabel("Events / Frame", color="#888899", fontsize=8)

    # Re-attach shade patches (cla() removes them)
    ax_main.add_patch(shade_lo)
    ax_main.add_patch(shade_hi)
    _update_shade_geom(f_min, f_max)   # reset to no clipping

    # ── Slider ────────────────────────────────────────────────────────────────
    ax_slider.cla()
    ax_slider.set_facecolor("#0d0d1f")
    for sp in ax_slider.spines.values():
        sp.set_edgecolor("#333355")
    ax_slider.tick_params(colors="#888899", labelsize=6)
    ax_slider.fill_between(eps_plot.index, eps_plot.values, step="mid",
                           color="#4fc3f7", alpha=0.2, linewidth=0)

    s = RangeSlider(ax_slider, "Clip  ", valmin=f_min, valmax=f_max,
                    valinit=(f_min, f_max), color="#2a9d8f",
                    handle_style={"facecolor": "white", "edgecolor": "#2a9d8f", "size": 10})
    s.label.set_color("#888899")
    s.label.set_fontsize(8)
    s.valtext.set_color("white")
    s.valtext.set_fontsize(8)
    s.on_changed(on_slider)
    slider_ref[0] = s

    fig.suptitle(
        f"[{idx+1} / {len(files)}]   {rel(path)}"
        f"     events: {len(df):,}     frames: {f_min}-{f_max}",
        color="white", fontsize=9, x=0.42, y=0.97)

    # Full draw once, then save background for blitting
    fig.canvas.draw()
    state["bg"] = fig.canvas.copy_from_bbox(ax_main.bbox)


def save_and_next(event=None):
    df = state["df"]
    lo, hi = int(state["lo"]), int(state["hi"])
    path = files[state["idx"]]
    clipped = df[(df["start_frame"] >= lo) & (df["start_frame"] <= hi)]
    if state.get("headerless"):
        clipped = clipped.drop(columns=["start_frame"])
    clipped.to_csv(path, index=False, header=not state.get("headerless"))
    print(f"Saved  {rel(path)}  ({len(df):,} -> {len(clipped):,} events, frames {lo}-{hi})")
    advance(1)


def delete_file(event=None):
    path = files[state["idx"]]
    os.remove(path)
    print(f"Deleted  {rel(path)}")
    files.pop(state["idx"])
    if state["idx"] >= len(files):
        state["idx"] = max(0, len(files) - 1)
    if files:
        draw_file()
    else:
        print("All files done.")
        plt.close("all")


def skip(event=None):
    print(f"Skipped  {rel(files[state['idx']])}")
    advance(1)


def prev(event=None):
    advance(-1)


def advance(d):
    new = state["idx"] + d
    if new < 0:
        return
    if new >= len(files):
        print("All files done.")
        plt.close("all")
        return
    state["idx"] = new
    draw_file()


def on_quit(event=None):
    plt.close("all")


def on_key(ev):
    if ev.key == "enter":    save_and_next()
    elif ev.key == "right":  skip()
    elif ev.key == "left":   prev()
    elif ev.key == "d":      delete_file()
    elif ev.key == "q":      on_quit()


btn_save.on_clicked(save_and_next)
btn_skip.on_clicked(skip)
btn_prev.on_clicked(prev)
btn_delete.on_clicked(delete_file)
btn_quit.on_clicked(on_quit)
fig.canvas.mpl_connect("key_press_event", on_key)

draw_file()
plt.show()
