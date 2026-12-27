
from dataset import get_dataset_records

train_records, validation_records, test_records = (
    get_dataset_records()
)

print("\nDATASET RECORD SPLIT")
print("=" * 45)

print("Training images:", len(train_records))
print("Validation images:", len(validation_records))
print("Testing images:", len(test_records))

# Verify there is no overlap between splits
# Compare actual file paths instead of image IDs
train_ids = {
    r["image_path"].resolve() for r in train_records
}

validation_ids = {
    r["image_path"].resolve() for r in validation_records
}

test_ids = {
    r["image_path"].resolve() for r in test_records
}

assert train_ids.isdisjoint(validation_ids)
assert train_ids.isdisjoint(test_ids)
assert validation_ids.isdisjoint(test_ids)

assert len(train_records) == 558
assert len(validation_records) == 139
assert len(test_records) == 498

print("\nSUCCESS: Dataset splits verified.")
