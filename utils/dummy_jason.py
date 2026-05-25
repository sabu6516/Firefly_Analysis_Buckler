import json
import random
import numpy as np

FPS = 30
NUM_FRAMES = 10_000
LAMBDA = 0.5         # mean flashes per frame
MAX_POS = 10.0         # meters

xyzt = []

for frame in range(NUM_FRAMES):
    # Poisson number of flashes in this frame
    num_flashes = np.random.poisson(LAMBDA)

    t = frame

    for _ in range(num_flashes):
        xyzt.append([
            random.uniform(-MAX_POS, MAX_POS),
            random.uniform(-MAX_POS, MAX_POS),
            random.uniform(-MAX_POS, MAX_POS),
            t
        ])

data = {"xyzt": xyzt}

with open("flash_data.json", "w") as f:
    json.dump(data, f, indent=4)

print(f"Total flashes: {len(xyzt)}")
print(f"Average flashes per frame: {len(xyzt) / NUM_FRAMES:.4f}")
