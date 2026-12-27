import torch

from patch_dataset import (
    CrowdPatchDataset,
    get_training_records,
    PATCH_SIZE
)

records = get_training_records()

dataset = CrowdPatchDataset(
    records,
    patches_per_image=4
)

print("\nVERIFYING PATCH COUNT PRESERVATION")
print("=" * 50)

errors = []

for index in range(len(dataset)):
    sample = dataset[index]

    # Count in the final downsampled density map
    output_count = sample["density"].sum().item()

    # Count returned by the dataset
    reported_count = sample["count"].item()

    error = abs(output_count - reported_count)

    if error > 0.001:
        errors.append((index, error))

print("Total patches checked:", len(dataset))
print("Count mismatches:", len(errors))

if errors:
    print("\nFirst mismatches:")
    for index, error in errors[:10]:
        print(f"Patch {index}: Error = {error:.6f}")
else:
    print("\nSUCCESS: All patch counts are preserved.")