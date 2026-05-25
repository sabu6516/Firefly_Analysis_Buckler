import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
import json


def build_spectrogram_from_xyzt(json_path, fps=30, chunk_duration_sec=10,
                                 filter_initial_frames=150):
    """
    Load xyzt JSON data and build a spectrogram matrix suitable for
    plot_global_freq_over_time_old.

    Parameters
    ----------
    json_path : str
        Path to the JSON file containing an "xyzt" key.
    fps : float
        Camera frame rate (frames per second).
    chunk_duration_sec : float
        Duration of each time chunk in seconds.
    filter_initial_frames : int
        Discard flash events in the first N frames (warm-up period).

    Returns
    -------
    spectrogram_matrix : ndarray, shape (num_chunks, num_freq_bins)
        Amplitude spectrum per time chunk (rows = time, cols = frequency).
    freqs : ndarray
        Frequency axis in Hz.
    chunk_duration_sec : float
        Same value passed in, for convenience.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    xyzt = np.array(data['xyzt'], dtype=float)
    t_frames = np.round(xyzt[:, 3]).astype(int)

    # Filter initial frames
    mask = t_frames > filter_initial_frames
    t_frames = t_frames[mask]

    # Build flash-count signal: number of flashes in each frame
    min_frame = t_frames.min()
    max_frame = t_frames.max()
    num_frames = max_frame - min_frame + 1
    counts = np.bincount(t_frames - min_frame, minlength=num_frames).astype(float)

    # Chunk parameters
    chunk_size = int(fps * chunk_duration_sec)  # frames per chunk
    num_chunks = len(counts) // chunk_size

    # Trim to exact multiple of chunk_size
    counts = counts[:num_chunks * chunk_size]

    # Reshape into (num_chunks, chunk_size) and FFT each chunk
    chunks = counts.reshape(num_chunks, chunk_size)

    # Subtract per-chunk mean to remove DC component
    chunks = chunks - chunks.mean(axis=1, keepdims=True)

    # Compute one-sided FFT amplitude for each chunk
    fft_result = np.fft.rfft(chunks, axis=1)
    amplitudes = np.abs(fft_result)

    # Frequency axis in Hz
    freqs = np.fft.rfftfreq(chunk_size, d=1.0 / fps)

    # Drop DC bin (index 0)
    spectrogram_matrix = amplitudes[:, 1:]
    freqs = freqs[1:]

    return spectrogram_matrix, freqs, chunk_duration_sec


def plot_global_freq_over_time_old(spectrogram_matrix, freqs, CHUNK_DURATION_SEC=10, xlim = [0,15]):
    fig, ax = plt.subplots(figsize=(14, 9), dpi=300, constrained_layout=True)
    num_time_chunks = spectrogram_matrix.shape[0]
    total_duration_sec = num_time_chunks * CHUNK_DURATION_SEC

    im = ax.imshow(
        spectrogram_matrix,
        aspect='auto',
        origin='lower',
        cmap='viridis',
        norm=LogNorm(vmin=np.percentile(spectrogram_matrix[spectrogram_matrix > 0], 5), 
                    vmax=spectrogram_matrix.max()),
        extent=[freqs.min(), freqs.max(), 0, total_duration_sec]
    )

    ax.set_xlabel('Frequency (Hz)', fontsize=12, labelpad=8)
    ax.set_ylabel('Time (s)', fontsize=12, labelpad=8)
    ax.set_title('Spectrogram: Global Flash Frequency Over Time', fontsize=13, fontweight='bold', pad=10)

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Amplitude (Log Scale)', fontsize=11, labelpad=8)

    ax.set_xlim(xlim)
    ax.tick_params(axis='both', which='major', labelsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.savefig('spectrogram.png', bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    json_path = "20250611_xyzt_view2.json"
    FPS = 30
    CHUNK_SEC = 10

    spectrogram_matrix, freqs, chunk_dur = build_spectrogram_from_xyzt(
        json_path, fps=FPS, chunk_duration_sec=CHUNK_SEC, filter_initial_frames=150
    )

    print(f"Spectrogram shape: {spectrogram_matrix.shape}")
    print(f"Frequency range: {freqs.min():.3f} - {freqs.max():.3f} Hz")
    print(f"Time chunks: {spectrogram_matrix.shape[0]} x {CHUNK_SEC}s = {spectrogram_matrix.shape[0] * CHUNK_SEC}s total")

    plot_global_freq_over_time_old(spectrogram_matrix, freqs, CHUNK_DURATION_SEC=CHUNK_SEC)