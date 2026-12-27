from patch_dataset import get_training_records
from dataset import get_dataset_records

# Get records directly
train_records, validation_records, test_records = (
    get_dataset_records()
)

# Get training records through patch_dataset
patch_train_records = get_training_records()

print("\nPATCH DATASET RECORD INTEGRATION")
print("=" * 50)

print("Training records:", len(train_records))
print("Validation records:", len(validation_records))
print("Testing records:", len(test_records))

print(
    "Patch training records:",
    len(patch_train_records)
)

# Verify both training record sources match
direct_paths = {
    r["image_path"].resolve() for r in train_records
}

patch_paths = {
    r["image_path"].resolve() for r in patch_train_records
}

assert direct_paths == patch_paths

print("\nSUCCESS: Patch dataset uses the centralized split.")