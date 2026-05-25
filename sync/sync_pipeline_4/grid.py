import numpy as np
from .stats import evaluate_cell_synchrony


def assign_events_to_grid(events, N, x_range, y_range):
    """Assign each flash event to a grid cell by its mean (x, y) position."""
    n_cells = max(1, 2 ** (N - 1))
    x_min, x_max = x_range
    y_min, y_max = y_range
    x_span = x_max - x_min
    y_span = y_max - y_min

    cell_events = {(r, c): [] for r in range(n_cells) for c in range(n_cells)}

    for e in events:
        if x_span == 0 or y_span == 0:
            col, row = 0, 0
        else:
            col = int(np.clip((e.mean_x - x_min) / x_span * n_cells, 0, n_cells - 1))
            row = int(np.clip((e.mean_y - y_min) / y_span * n_cells, 0, n_cells - 1))
        cell_events[(row, col)].append(e)

    return cell_events


def compute_grid_synchrony(events, N, t_window_start, n_frames,
                            min_events, mc_sims, x_range, y_range):
    """Divide 2-D space into a 2^(N-1) × 2^(N-1) grid and evaluate synchrony per cell."""
    n_cells     = max(1, 2 ** (N - 1))
    grid        = np.full((n_cells, n_cells), np.nan)
    cell_events = assign_events_to_grid(events, N, x_range, y_range)

    for r in range(n_cells):
        for c in range(n_cells):
            grid[r, c] = evaluate_cell_synchrony(
                cell_events[(r, c)], t_window_start, n_frames, min_events, mc_sims
            )

    return grid
