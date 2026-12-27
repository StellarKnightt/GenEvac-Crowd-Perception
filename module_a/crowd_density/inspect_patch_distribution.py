
from collections import defaultdict

import numpy as np

from patch_dataset import (
    CrowdPatchDataset,
    get_training_records
)


records = get_training_records()

dataset = CrowdPatchDataset(
    records,
    patches_per_image=4
)

results = defaultdict(list)

print("\nANALYSING PATCH DISTRIBUTION")
print("=" * 50)

for index in range(len(dataset)):

    sample = dataset[index]

    count = sample["count"].item()
    part = sample["part"]

    results[part].append(count)


for part, counts in results.items():

    counts = np.array(counts)

    total = len(counts)

    empty = np.sum(counts < 0.01)
    low = np.sum((counts >= 0.01) & (counts < 1))
    medium = np.sum((counts >= 1) & (counts < 10))
    dense = np.sum(counts >= 10)

    print(f"\n{part}")
    print("-" * 40)

    print("Total patches:", total)
    print(f"Empty patches (<0.01): {empty} ({empty / total * 100:.2f}%)")
    print(f"Low-count patches (0.01-1): {low} ({low / total * 100:.2f}%)")
    print(f"Medium-count patches (1-10): {medium} ({medium / total * 100:.2f}%)")
    print(f"Dense patches (>=10): {dense} ({dense / total * 100:.2f}%)")

    print("\nCount statistics:")
    print(f"Minimum: {counts.min():.4f}")
    print(f"Maximum: {counts.max():.4f}")
    print(f"Mean: {counts.mean():.4f}")
    print(f"Median: {np.median(counts):.4f}")


print("\nSUCCESS: Patch distribution analysis completed.")
