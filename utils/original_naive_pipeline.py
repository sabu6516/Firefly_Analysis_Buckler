import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.stats import poisson, chi2
import csv
import os

def plot_distributions(k_labels, obs_freq, exp_freq, exp_error, mu):
    # plot expected vs observed frequencies 
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)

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


def _chisq_poisson(counts, plot, file):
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

    # Print a formatted table for obs and exp counts
    if file is not None:
        with open("./chisq_results.txt", 'a') as t:
            t.write(f"Results for {file}:\n")
            t.write(f"{'k':<10}{'Observed':<15}{'Expected':<15}\n")
            t.write("-" * 40 + "\n")
            for k, o, e in zip(k_vals, obs, exp):
                t.write(f"{k:<10}{o:<15}{e:<15.2f}\n\n")
    print(f"{'k':<10}{'Observed':<15}{'Expected':<15}")
    print("-" * 40)
    for k, o, e in zip(k_vals, obs, exp):
        print(f"{k:<10}{o:<15}{e:<15.2f}")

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
    
    df = len(exp) - 2 # fail the test if samples are too low
    if df <= 0:
        # Not enough categories for a valid test after merging.
        return np.nan, np.nan, np.nan
    
    # Calculate the log(p) here to avoid possible machine epsilon errors
    log_p = chi2.logsf(chi_stat, df)
    return chi_stat, log_p, mu

def is_synchronous(counts, alpha = 0.05, plot = False, file=None):
    # Function to test how well the counts data fits a Chi Squared distribution
    # We assume the counts data is created by random independent Poisson events
    # as our Null hypothesis. We calculate the probability of counts occuring
    # by chance, p, and if p < some significant threshold (0.05 by default)
    # then we can reject the null hypothesis. A rejection would imply that
    # the given sequence of events, counts, has occured through intentional
    # co-occurances through the indviduals. 

    chi_stat, p, mu = _chisq_poisson(counts, plot, file)
    if np.isnan(chi_stat):
        return False, np.nan, np.nan
    return chi_stat, p, mu


def format_log_p_value(log_p):
    try:
        #Converts log p-value to scientific notation string of p
        log10_p = log_p / np.log(10)
        # Get the exponent and mantissa
        exponent = np.floor(log10_p)
        mantissa = 10**(log10_p - exponent)
        if not np.isfinite(mantissa):
            return 0
        else:
            return f"{mantissa:.2f}e{int(exponent)}"
    except:
        return 0

def read_csv_to_array(file_path):
    """Read CSV file and return as 2D array (list of lists)"""
    data = []
    with open(file_path, 'r') as f:
        csv_reader = csv.reader(f)
        for row in csv_reader:
            data.append(row)
    return data

def write_sync_results_csv(file_path, row):
    with open(file_path, 'a', newline='') as f:
        csv_writer = csv.writer(f)
        
        csv_writer.writerow(row)

def get_csv_files(folder_path):
    csv_files = []
    
    for item in os.listdir(folder_path):
        full_path = os.path.join(folder_path, item)
        if os.path.isfile(full_path) and item.endswith('.csv'):
            csv_files.append(full_path)

    return csv_files

def get_directories(folder_path):
    directories = []
    
    for item in os.listdir(folder_path):
        full_path = os.path.join(folder_path, item)
        
        if os.path.isdir(full_path) and not item.startswith('_'):
            directories.append(full_path)
    
    return directories

def detect_frame_interval(time_data):
    """
    Detect the typical frame interval from time data
    """
    time_diffs = np.diff(time_data)
    time_diffs = time_diffs[time_diffs > 0]
    
    if len(time_diffs) == 0:
        return None

    return np.median(time_diffs) 


fp = 'Z:/Fireflies Citizen Science/_dataset'

for dir_path in get_directories(fp):
    for file_path in get_csv_files(dir_path):
        print(dir_path[len(fp):])
        xyzt = np.array(read_csv_to_array(file_path), dtype=float)
        
        
        frame_interval = detect_frame_interval(xyzt[:, 3])
        print(frame_interval)
        print(1/30.0)
        t = xyzt[:, 3]
        t = np.sort(t)
        t_frames = np.round(t / frame_interval).astype(int)
        
        # Subtract minimum value
        t_normalized = t_frames - t_frames.min()
        
        gap_threshold = 30*30
        t_collapsed = np.zeros_like(t_normalized)
        t_collapsed[0] = t_normalized[0]
        
        cumulative_offset = 0
        for i in range(1, len(t_normalized)):
            gap = t_normalized[i] - t_normalized[i-1]
            if gap > gap_threshold:
                # Collapse the gap to 1 frame difference
                cumulative_offset += gap - 1
            t_collapsed[i] = t_normalized[i] - cumulative_offset

        # Eliminate frames before 5 seconds
        num = 0
        for i,time in enumerate(t_collapsed):
            if time > (1/frame_interval)*5:
                t_collapsed = t_collapsed[i:]
                num = i
                break

        n = np.bincount(t_normalized)
        #n[n > 20] = 0 # Filtering outliers
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10,4), dpi=150)
        plt.bar(np.arange(len(n)), n, color='#78a6d2', edgecolor='black', rasterized=True)
        plt.xlabel("Frame # (- min frame)", fontsize=8)
        plt.ylabel("Counts", fontsize=8)
        plt.title("Counts per Frame on s2715bw (No gap elimination)", fontsize=10)
        plt.savefig(f"C:/Users/Sam/Desktop/CODING/Fireflies/CountsPerFrame/{dir_path[len(fp):]}_no_gap_elimination.png")

        stat, log_p_val, mu = is_synchronous(n, plot=False, file=dir_path[len(fp):])
        p_val = format_log_p_value(log_p_val)

        print("Max bin count detected:", n.argmax())
        print(n.argmax())
        max_frame = n.argmax()
        mask = t_collapsed == max_frame
        t = t[i:]
        original_times = t[mask]
        #print(f"Original timestamps: {original_times[:50]}")  # First 50
        #print(f"Unique timestamps: {np.unique(original_times)}")
        #max_frame_og = np.unique(original_times)[0]

        #write_sync_results_csv("C:/Users/Sam/Desktop/CODING/Fireflies/sync_results.csv", [dir_path[len(fp):], p_val, max_frame_og, len(original_times)])

