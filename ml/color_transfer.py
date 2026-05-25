import numpy as np
import cv2
import os
import glob

def read_file(source_path, target_path):
    s = cv2.imread(source_path)
    s = cv2.cvtColor(s, cv2.COLOR_BGR2LAB)
    t = cv2.imread(target_path)
    t = cv2.cvtColor(t, cv2.COLOR_BGR2LAB)
    return s, t

def get_mean_and_std(x):
    x_mean, x_std = cv2.meanStdDev(x)
    x_mean = np.hstack(np.around(x_mean, 2))
    x_std = np.hstack(np.around(x_std, 2))
    return x_mean, x_std

def color_transfer(source_dir, target_dir, result_dir):
    # Find all PNG files in each directory
    source_files = sorted(glob.glob(os.path.join(source_dir, '*.png')))
    target_files = sorted(glob.glob(os.path.join(target_dir, '*.png')))

    # Ensure result directory exists
    os.makedirs(result_dir, exist_ok=True)

    # Process matching pairs
    for n, (s_path, t_path) in enumerate(zip(source_files, target_files)):
        print(f"Converting picture {n+1}...")
        s, t = read_file(s_path, t_path)
        s_mean, s_std = get_mean_and_std(s)
        t_mean, t_std = get_mean_and_std(t)

        height, width, channel = s.shape
        for i in range(height):
            for j in range(width):
                for k in range(channel):
                    x = s[i, j, k]
                    x = ((x - s_mean[k]) * (t_std[k] / s_std[k])) + t_mean[k]
                    x = round(x)
                    x = 0 if x < 0 else 255 if x > 255 else x
                    s[i, j, k] = x

        s = cv2.cvtColor(s, cv2.COLOR_LAB2BGR)
        result_path = os.path.join(result_dir, f'r{n+1}.png')
        cv2.imwrite(result_path, s)

# Example usage
color_transfer('source', 'target', 'result')
