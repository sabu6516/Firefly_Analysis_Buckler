import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import poisson, chi2
import matplotlib.colors as colors
import multiprocessing as mp
from tqdm import tqdm

def counts_from_data(data, n_frames):
    # This just converts xyt data into counts data, ie how many flashes are in each frame, leaving 0s for empty frames.
    frames = data[:, 2].astype(int)
    counts = np.zeros(n_frames, dtype=int)
    for f in frames:
        counts[f] += 1
    return counts

def plot_distributions(k_labels, obs_freq, exp_freq, exp_error, mu):
    # plot expected vs observed frequencies 
    fig, ax = plt.subplots(figsize=(4, 3), dpi=150)

    # Plot the observed frequencies as a bar chart
    ax.bar(k_labels, obs_freq, color='#78a6d2', edgecolor='black', label='Observed')

    # Plot the experimental frequencies as a line with markers
    #ax.plot(k_labels, exp_freq, 's-', color='#d9544d', linewidth=2, label='Expected (Poisson)')
    ax.errorbar(k_labels, exp_freq, yerr=exp_error, fmt='s-', color='#d9544d', linewidth=2, label='Expected', capsize=3)

    ax.set_yscale('log')
    ax.set_xlabel('N (Flashes per Frame)', fontsize=8)
    ax.set_ylabel('pdf(N)', fontsize=8)
    ax.set_title(f'Observed vs. Expected for Poisson(μ={mu:.2f})', fontsize=10)
    ax.tick_params(axis='both', which='major', labelsize=7)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(fontsize='small')
    plt.tight_layout()
    plt.show()


def _chisq_poisson(counts, plot, lambd=None):
    # Runs the chisquare test on our observed counts data, and compares to the expected result under Poisson(mu)
    counts = np.asarray(counts, dtype=int)
    n = counts.size

    ##TODO mu is currently set to the average count in the spatio-temporal window. This allows
    # potential for temporal bias through over / under sampling. This should be changed to some
    # global average, or a larger window. More thought is needed for this selection.
    mu = counts.mean()
    if mu == 0:
        return np.nan, np.nan

    # The test we're now going to set up is essentially saying, "given mu, how many times should we have counts = 1,2,3,4,5,..."
    # That's our null hypothesis. We then fit the probability of those events to the actual observed sequence.
    # By comparing the null hypothesis (probability of co-ocurrences under Poisson(mu)) to the observed data sequence,
    # we can then run a Chi-Squared test to see how different the observation is from the expected. The larger the 
    # difference, the less likely that our null hypothesis is true.

    # observation counts histogram (see Sarfati 2022 knulli paper S4)
    obs = np.bincount(counts)

    # expected histogram under Poisson(mu)
    k_vals = np.arange(obs.size)
    exp = poisson.pmf(k_vals, mu) * n

    # merge tail so exp >= 5
    while exp.size > 2 and exp[-1] < 5:
        exp[-2] += exp[-1]
        obs[-2] += obs[-1]
        exp = exp[:-1]
        obs = obs[:-1]

    if plot:
        plot_k_vals = np.arange(len(obs)) 
        obs_freq = obs / n
        exp_freq = exp / n
        exp_error = np.sqrt(exp) / n
        plot_distributions(plot_k_vals, obs_freq, exp_freq, exp_error, mu)

    chi_stat = ((obs - exp) ** 2 / exp).sum() # formula definition of chi squared test
    df = len(exp) - 2
    p = 1 - chi2.cdf(chi_stat, df)
    return chi_stat, p


def is_synchronous(counts, alpha=0.05, plot=False, lambd=None):
    chi_stat, p = _chisq_poisson(counts, plot, lambd)
    if np.isnan(chi_stat):
        return False, np.nan, np.nan
    reject = p < alpha
    return reject, chi_stat, p

def generate_synthetic_data(n_synchronous, n_frames, lambd):
    frames = 10_000

    counts = np.random.poisson(lam=lambd, size=frames) # Generate random counts
    t = np.repeat(np.arange(frames), counts)

    n = len(t)

    # Generate random data basxed on counts
    pixel_number = 1000
    df = np.column_stack((
        np.random.randint(0, pixel_number, size=(n, 1)), # x coords
        np.random.randint(0, pixel_number, size=(n, 1)), # y coords
        t # t coords
    ))

    sync_pixels = [(0,i) for i in range(n_synchronous)]  # synchronized pixels TODO: Make center pixels for vis

    frame_start = 0
    frame_end = 10_000
    sync_frames = np.arange(frame_start, frame_end, n_frames)

    sync_rows = np.array([[x, y, t0] for t0 in sync_frames for (x,y) in sync_pixels])
    #print(sync_rows)
    df = np.concatenate([df, sync_rows], axis=0)

    # Then we convert xyt data into counts. Note that max frames != max(df["t"]), but is instead the last possible time for events
    # to occur. You will define time to be something like 0-100000, and then for every t there is some chance of events happening.
    counts = counts_from_data(df, frames)

    # Then we run the stats!
    _, _, p_val = is_synchronous(counts, lambd=lambd, plot=False)

    return p_val

def run_pvalue_trials(n_trials, n_synchronous, n_frames, lambd):
    p_vals = []
    for _ in range(n_trials):
        p = generate_synthetic_data(n_synchronous, n_frames, lambd)
        #p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.isnan(p):
            p_vals.append(p)
    return p_vals
    


def _evaluate_combo(args):
    """Helper for parallel processing"""
    lambd, n_frames, n_synchronous, n_trials = args
    p_vals = run_pvalue_trials(n_trials, n_synchronous, n_frames, lambd)
    
    if len(p_vals) == 0:
        return np.nan
    
    mean_p = np.mean(p_vals)

    return mean_p
    

def generate_pvalue_heatmap(n_frames_range, lambda_range, n_synchronous=5, n_trials=50):
    """
    Generate a heatmap of mean p-values across different n_frames and lambda values,
    using multiprocessing for speed. Progress bar included.
    """
    # All parameter combinations
    combos = [(lambd, n_frames, n_synchronous, n_trials) 
              for lambd in lambda_range for n_frames in n_frames_range]

    # Run in parallel w/ progress bar
    with mp.Pool() as pool:
        results = list(tqdm(pool.imap(_evaluate_combo, combos, chunksize=1),
                            total=len(combos),
                            desc="Simulations"))

    pvalue_matrix = np.array(results).reshape(len(lambda_range), len(n_frames_range))


    return pvalue_matrix

def plot_pvalue_heatmap(pvalue_matrix, n_frames_range, lambda_range, 
                       title="P-value Heatmap", figsize=(10, 8)):
    """
    Plot a heatmap of p-values with colormap centered at p=0.05
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=150)

    vmin = np.nanmin(pvalue_matrix)
    vmax = np.nanmax(pvalue_matrix)
    center_value = 0.05

    # Fix if center not within limits
    if not (vmin < center_value < vmax):
        norm = colors.Normalize(vmin=vmin, vmax=vmax)
    else:
        norm = colors.TwoSlopeNorm(vmin=vmin, vcenter=center_value, vmax=vmax)

    im = ax.imshow(pvalue_matrix.T, aspect='auto', cmap='viridis_r',
                   interpolation='nearest', norm=norm)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('P-value', rotation=270, labelpad=15, fontsize=12)

    vmin, vmax = im.get_clim()
    ticks = [vmin]
    if vmin < 0.05 < vmax:   # add tick at .05
        ticks.append(0.05)
    ticks.append(vmax)

    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.2f}" for t in ticks])

    # X ticks (lambda)
    n_xticks = min(10, len(lambda_range))
    x_tick_indices = np.linspace(0, len(lambda_range) - 1, n_xticks, dtype=int)
    ax.set_xticks(x_tick_indices)
    ax.set_xticklabels([f"{lambda_range[i]:.2f}" for i in x_tick_indices])

    # Y ticks
    n_yticks = min(10, len(n_frames_range))
    y_tick_indices = np.linspace(0, len(n_frames_range) - 1, n_yticks, dtype=int)
    ax.set_yticks(y_tick_indices)
    ax.set_yticklabels([f"{n_frames_range[i]:.0f}" for i in y_tick_indices])

    ax.set_xlabel('Lambda', fontsize=12)
    ax.set_ylabel('Time Between Sync Events (frames)', fontsize=12)
    ax.set_title(title, fontsize=14, pad=20, fontweight='bold')

    plt.tight_layout()
    plt.show()

    return im


if __name__ == "__main__":
    
    n_frames_range = np.arange(1, 1000, 100)
    lambda_range = np.arange(.1, 1, .03)
    n_sync = 10
    n_trials = 100
    # Generate the heatmap data
    pvalue_matrix = generate_pvalue_heatmap(
        n_frames_range=n_frames_range,
        lambda_range=lambda_range,
        n_synchronous=n_sync,
        n_trials=n_trials
    )
    
    plot_pvalue_heatmap(
        pvalue_matrix, 
        n_frames_range, 
        lambda_range,
        title=f"Average P-value Heatmap (10 Fixed Sync Pixels)"
    )

    print("Max p-value:", np.nanmax(pvalue_matrix))
    print("Min p-value:", np.nanmin(pvalue_matrix))
    print("Mean p-value:", np.nanmean(pvalue_matrix))
