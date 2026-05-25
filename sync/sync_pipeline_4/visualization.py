import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from .events import build_ideal_counts
from .grid import assign_events_to_grid


def save_count_plots(events, grid, N, t_window_start, n_frames,
                     x_range, y_range, root_dir='Countplots'):
    """
    For every non-sparse cell, save a frame-resolution ideal_counts time-series plot.

    Directory structure:
        {root_dir}/N{N}/counts_x{col}_y{row}.png
    """
    n_cells = max(1, 2 ** (N - 1))
    out_dir = os.path.join(root_dir, f'N{N}')
    os.makedirs(out_dir, exist_ok=True)

    cell_events = assign_events_to_grid(events, N, x_range, y_range)

    for r in range(n_cells):
        for c in range(n_cells):
            if np.isnan(grid[r, c]):
                continue

            counts = build_ideal_counts(cell_events[(r, c)], t_window_start, n_frames)
            mu     = counts.mean()

            fig, ax = plt.subplots(figsize=(10, 3), dpi=120)
            ax.plot(counts, linewidth=0.8, color='#78a6d2', label='Active events/frame')
            ax.axhline(mu, color='#d9544d', linewidth=1.2, linestyle='--',
                       label=f'Mean = {mu:.3f}')

            ax.set_xlabel('Frame index (relative to window start)', fontsize=8)
            ax.set_ylabel('Active events per frame', fontsize=8)
            ax.set_title(
                f'N={N} ({n_cells}×{n_cells})  |  cell (x={c}, y={r})  |  '
                f'n_events={len(cell_events[(r, c)])}',
                fontsize=8
            )
            ax.legend(fontsize=7)
            ax.tick_params(labelsize=7)
            plt.tight_layout()

            fname = os.path.join(out_dir, f'counts_x{c}_y{r}.png')
            plt.savefig(fname, bbox_inches='tight', dpi=300)
            plt.close(fig)

    print(f"    Count plots saved → {out_dir}/")


def plot_heatmaps(grids, N_values, x_range, y_range,
                  output_path='sync_heatmap.png', show_plot=True, label=''):
    """
    One figure with one subplot per N value.
    grids : {N: 2-D grid array of p-values (0-1)}
    label : species label shown in the figure title
    """
    n_cols = len(N_values)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5), dpi=300)
    if n_cols == 1:
        axes = [axes]

    # Power-law stretch so ticks stay linearly spaced while colors crowd near p=0
    _gamma = 0.3
    _t = np.linspace(0, 1, 256)
    _colors = plt.cm.YlOrRd_r(_t ** _gamma)
    cmap = mcolors.LinearSegmentedColormap.from_list('YlOrRd_r_stretched', _colors)
    cmap.set_bad(color='lightgrey')
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)

    last_im = None
    for ax, N in zip(axes, N_values):
        grid    = grids[N].copy()
        n_cells = max(1, 2 ** (N - 1))

        grid_masked = np.ma.masked_where(np.isnan(grid), grid)

        im = ax.imshow(
            grid_masked,
            aspect='auto', cmap=cmap, norm=norm,
            origin='lower', interpolation='nearest',
            extent=[x_range[0], x_range[1], y_range[0], y_range[1]]
        )
        last_im = im

        ax.set_title(f'N={N}  ({n_cells}x{n_cells})', fontsize=11, fontweight='bold')
        ax.set_xlabel('x (m)', fontsize=9)
        ax.set_ylabel('y (m)', fontsize=9)
        ax.tick_params(labelsize=7)

        x_edges = np.linspace(x_range[0], x_range[1], n_cells + 1)
        y_edges = np.linspace(y_range[0], y_range[1], n_cells + 1)
        for xe in x_edges[1:-1]:
            ax.axvline(xe, color='black', linewidth=0.8, alpha=0.6)
        for ye in y_edges[1:-1]:
            ax.axhline(ye, color='black', linewidth=0.8, alpha=0.6)

    title = f'Synchrony Heatmap - {label}' if label else 'Synchrony Heatmap'
    fig.suptitle(title, fontsize=13, fontweight='bold', fontstyle='italic')
    plt.tight_layout(rect=[0, 0, 0.88, 1.0])

    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label('p-value', rotation=0, labelpad=20, fontsize=8)

    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"  Saved: {output_path}")

    if show_plot:
        plt.show()

    plt.close(fig)
