import os
import glob
import random
from PIL import Image

import torch

datasetB = "C:/Users/Sam/Desktop/CODING/Fireflies/datasets/frontalis/tvtr/test/firefly"
datasetA = "C:/Users/Sam/Desktop/CODING/Fireflies/datasets/initial/firefly"
output_root = "C:/Users/Sam/Desktop/CODING/Fireflies/CycleGanResults"

trainA = os.path.join(output_root, "trainA")
trainB = os.path.join(output_root, "trainB")
testA  = os.path.join(output_root, "testA")
testB  = os.path.join(output_root, "testB")

for folder in [trainA, trainB, testA, testB]:
    os.makedirs(folder, exist_ok=True)

# Parameters
test_split = 0.1
resize_size = (52, 52)   # Resize all images to 52x52

def split_and_resize(input_folder, train_folder, test_folder, exts=[".png"]):
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(input_folder, f"*{ext}")))
    random.shuffle(files)

    split_idx = int(len(files) * (1 - test_split))
    train_files, test_files = files[:split_idx], files[split_idx:]

    for i, f in enumerate(train_files):
        img = Image.open(f).convert("RGB").resize(resize_size)
        img.save(os.path.join(train_folder, f"{i:05d}.jpg"))

    for i, f in enumerate(test_files):
        img = Image.open(f).convert("RGB").resize(resize_size)
        img.save(os.path.join(test_folder, f"{i:05d}.jpg"))

    print(f"{len(train_files)} train, {len(test_files)} test from {input_folder}")

# Process datasets
split_and_resize(datasetA, trainA, testA)
split_and_resize(datasetB, trainB, testB)
