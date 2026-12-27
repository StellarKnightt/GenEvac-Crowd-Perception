import torch

from patch_dataset import (
    CrowdPatchDataset,
    get_training_records
)

records = get_training_records()

dataset = CrowdPatchDataset(
    records,
    patches_per_image=4,
    seed=42,
    randomize_each_epoch=True
)

# Generate crops for epoch 0
dataset.set_epoch(0)
epoch_0_first = dataset[0]["image"]

# Generate crops for epoch 1
dataset.set_epoch(1)
epoch_1 = dataset[0]["image"]

# Return to epoch 0
dataset.set_epoch(0)
epoch_0_repeat = dataset[0]["image"]

print("\nVERIFYING EPOCH-DEPENDENT CROPPING")
print("=" * 50)

print(
    "Epoch 0 vs Epoch 1 identical:",
    torch.equal(epoch_0_first, epoch_1)
)

print(
    "Epoch 0 vs repeated Epoch 0 identical:",
    torch.equal(epoch_0_first, epoch_0_repeat)
)

assert not torch.equal(epoch_0_first, epoch_1), (
    "Crops did not change between epochs."
)

assert torch.equal(epoch_0_first, epoch_0_repeat), (
    "Crops are not reproducible."
)

print("\nSUCCESS: Epoch-dependent cropping verified.")