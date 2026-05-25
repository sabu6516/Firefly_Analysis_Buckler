import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

FRAME = 10.0
PLAYBACK_FPS = 30
DT = 0.1

N = 150
K = 4.0   


def get_colors_and_sizes(phase):
    brightness = ((np.cos(phase) + 1) / 2) ** 8
    colors = np.zeros((len(phase), 4))
    colors[:, 0] = 1.0
    colors[:, 1] = 1.0
    colors[:, 2] = 0.2
    colors[:, 3] = brightness * 0.9 + 0.1
    sizes = 20 + brightness * 80
    return colors, sizes



positions = np.column_stack((
    np.random.uniform(-FRAME, FRAME, N),
    np.random.uniform(-FRAME, FRAME, N)
))
phases   = np.zeros(N)# all start in phase
omegas   = np.random.normal(1.0, 0.1, N)
headings = np.random.uniform(0, 2 * np.pi, N)


plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8, 8))
fig.patch.set_facecolor('black')
ax.set_facecolor('#111111')
ax.set_xlim(-FRAME, FRAME)
ax.set_ylim(-FRAME, FRAME)
ax.set_aspect('equal')
ax.axis('off')
plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

init_colors, init_sizes = get_colors_and_sizes(phases)
scatter = ax.scatter(
    positions[:, 0], positions[:, 1],
    s=init_sizes, c=init_colors, edgecolors='none', zorder=1
)


def update(frame):
    global positions, phases, headings

    # Kuramoto: all-to-all coupling
    diff_phase   = phases.reshape(1, N) - phases.reshape(N, 1)
    sum_coupling = np.sum(np.sin(diff_phase), axis=1)
    d_phase      = omegas + (K / (N - 1)) * sum_coupling
    phases[:]    = (phases + d_phase * DT) % (2 * np.pi)

    # Correlated random walk
    headings  += np.random.uniform(-0.2, 0.2, N)
    positions += 0.05 * np.column_stack((np.cos(headings), np.sin(headings)))

    # Toroidal wrap
    positions[:, 0] = ((positions[:, 0] + FRAME) % (2 * FRAME)) - FRAME
    positions[:, 1] = ((positions[:, 1] + FRAME) % (2 * FRAME)) - FRAME

    colors, sizes = get_colors_and_sizes(phases)
    scatter.set_offsets(positions)
    scatter.set_facecolors(colors)
    scatter.set_sizes(sizes)
    return scatter,


SAVE_VIDEO = True

SAVE_FRAMES = 1800

ani = FuncAnimation(
    fig, update,
    frames=SAVE_FRAMES if SAVE_VIDEO else None,
    interval=int(1000 / PLAYBACK_FPS),
    blit=False,
    cache_frame_data=False
)

if SAVE_VIDEO:
    ani.save(
        'demo1_full_sync.mp4', writer='ffmpeg',
        fps=PLAYBACK_FPS, dpi=150,
        savefig_kwargs={'facecolor': 'black'}
    )
    print('Saved demo1_full_sync.mp4')
else:
    plt.show()
