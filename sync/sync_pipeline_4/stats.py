import numpy as np
import mpmath
from .events import build_ideal_counts


def _chisq_poisson(counts, exp):
    """
    Chi-square goodness-of-fit between observed counts and expected histogram.
    Returns (chi_stat, p_val) where p_val is in (0, 1).
    """
    counts = np.asarray(counts, dtype=int)
    exp    = np.asarray(exp,    dtype=float)

    mu = counts.mean()
    if mu == 0:
        return np.nan, np.nan

    obs = np.bincount(counts)

    max_len = max(obs.size, exp.size)
    obs = np.pad(obs, (0, max_len - obs.size))
    exp = np.pad(exp, (0, max_len - exp.size))

    while exp.size > 2 and exp[-1] < 5:
        exp[-2] += exp[-1]
        obs[-2] += obs[-1]
        exp = exp[:-1]
        obs = obs[:-1]

    with np.errstate(divide='ignore', invalid='ignore'):
        chi_stat = float(((obs - exp) ** 2 / exp).sum())

    df = len(exp) - 2
    if df <= 0:
        return np.nan, np.nan

    mpmath.mp.dps = 50
    p_val_mp = mpmath.gammainc(df / 2.0, chi_stat / 2.0, regularized=True)
    p_val    = float(p_val_mp)
    return chi_stat, p_val


def _monte_carlo_expected(events_in_cell, n_frames, sims):
    """
    Monte Carlo null: randomly re-place each event's cleaned_sequence
    (preserving its binary detection pattern and duration) in the time window.
    """
    exp_sum = np.array([], dtype=float)

    for _ in range(sims):
        synthetic_counts = np.zeros(n_frames, dtype=int)

        for e in events_in_cell:
            seq_array    = np.array(list(e.cleaned_sequence), dtype=int)
            seq_len      = len(seq_array)
            duration     = int(e.duration)
            max_start    = max(1, n_frames - duration - 1)
            random_start = np.random.randint(0, max_start)
            end          = random_start + seq_len
            clip_end     = min(end, n_frames)
            synthetic_counts[random_start:clip_end] += seq_array[:clip_end - random_start]

        synth_hist = np.bincount(synthetic_counts)

        max_len    = max(len(exp_sum), len(synth_hist))
        exp_sum    = np.pad(exp_sum,    (0, max_len - len(exp_sum)))
        synth_hist = np.pad(synth_hist, (0, max_len - len(synth_hist)))
        exp_sum   += synth_hist

    return exp_sum / sims


def evaluate_cell_synchrony(events_in_cell, t_window_start, n_frames,
                             min_events, mc_sims):
    if len(events_in_cell) < min_events:
        return np.nan

    counts   = build_ideal_counts(events_in_cell, t_window_start, n_frames)
    exp_hist = _monte_carlo_expected(events_in_cell, n_frames, mc_sims)

    chi_stat, p_val = _chisq_poisson(counts, exp_hist)

    if np.isnan(chi_stat) or np.isnan(p_val):
        return np.nan

    return float(p_val)
