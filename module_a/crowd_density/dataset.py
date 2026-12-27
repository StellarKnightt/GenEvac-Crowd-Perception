from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ShanghaiTech_Crowd_Counting_Dataset"
)

DENSITY_ROOT = (
    PROJECT_ROOT
    / "runs"
    / "module_a"
    / "shanghaitech_density_maps"
)

PARTS = ["part_A_final", "part_B_final"]
# Images intentionally excluded during annotation cleaning
EXCLUDED_IMAGES = {
    ("part_A_final", "train_data", "IMG_141"),
    ("part_A_final", "train_data", "IMG_228"),
    ("part_A_final", "train_data", "IMG_36"),
}


# --------------------------------------------------
# 2. Collect matching image and density map paths
# --------------------------------------------------

def collect_records(part, split):
    image_dir = IMAGE_ROOT / part / split / "images"
    density_dir = DENSITY_ROOT / part / split

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    if not density_dir.exists():
        raise FileNotFoundError(f"Density directory not found: {density_dir}")

    image_paths = sorted(image_dir.glob("*.jpg"))

    if not image_paths:
        raise RuntimeError(f"No images found in: {image_dir}")

    records = []
    excluded_count = 0
    missing_maps = []

    for image_path in image_paths:

        # Skip images intentionally excluded during cleaning
        exclusion_key = (part, split, image_path.stem)

        if exclusion_key in EXCLUDED_IMAGES:
            excluded_count += 1
            continue

        density_path = density_dir / f"{image_path.stem}.npy"

        # Do not silently ignore unexpected missing density maps
        if not density_path.exists():
            missing_maps.append(image_path.name)
            continue

        records.append({
            "image_path": image_path,
            "density_path": density_path,
            "part": part,
            "image_id": image_path.stem
        })

    if missing_maps:
        raise FileNotFoundError(
            f"Missing density maps in {part}/{split}: {missing_maps}"
        )

    if excluded_count:
        print(
            f"Skipped {excluded_count} intentionally excluded images "
            f"from {part}/{split}."
        )

    return records


# --------------------------------------------------
# 3. PyTorch Dataset
# --------------------------------------------------

class ShanghaiTechDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        # Load image
        image = cv2.imread(str(record["image_path"]))

        if image is None:
            raise RuntimeError(
                f"Could not read image: {record['image_path']}"
            )

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load density map
        density = np.load(record["density_path"]).astype(np.float32)

        # Verify dimensions
        if density.ndim != 2:
            raise ValueError(
                f"Invalid density map dimensions: {record['density_path']}"
            )

        if density.shape != image.shape[:2]:
            raise ValueError(
                f"Image and density map dimensions do not match: "
                f"{record['image_id']}"
            )

        # Validate density values
        if not np.isfinite(density).all() or np.any(density < 0):
            raise ValueError(
                f"Invalid values in density map: {record['density_path']}"
            )

        # Normalize image to [0, 1]
        image = image.astype(np.float32) / 255.0

        # Convert image: HWC -> CHW
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()

        # Convert density map to tensor: H x W -> 1 x H x W
        density_tensor = torch.from_numpy(density).unsqueeze(0)

        # Total people represented by the density map
        count = torch.tensor(
            float(density.sum()),
            dtype=torch.float32
        )

        return {
            "image": image_tensor,
            "density": density_tensor,
            "count": count,
            "part": record["part"],
            "image_id": record["image_id"]
        }


# --------------------------------------------------
# 4. Create train, validation and test datasets
# --------------------------------------------------

def get_dataset_records(validation_fraction=0.20, seed=42):

    if not 0 < validation_fraction < 1:
        raise ValueError(
            "validation_fraction must be between 0 and 1."
        )

    train_records = []
    validation_records = []
    test_records = []

    rng = np.random.default_rng(seed)

    for part in PARTS:

        # Official training images
        records = collect_records(part, "train_data")

        # Reproduce deterministic train-validation split
        indices = rng.permutation(len(records))

        validation_count = max(
            1,
            int(round(len(records) * validation_fraction))
        )

        validation_indices = set(
            indices[:validation_count].tolist()
        )

        for index, record in enumerate(records):

            if index in validation_indices:
                validation_records.append(record)
            else:
                train_records.append(record)

        # Official test images remain untouched
        test_records.extend(
            collect_records(part, "test_data")
        )

    return train_records, validation_records, test_records

def create_dataloaders(
    batch_size=1,
    validation_fraction=0.20,
    seed=42,
    num_workers=0
):

    if batch_size != 1:
        raise ValueError(
            "Use batch_size=1 because ShanghaiTech images "
            "have varying dimensions."
        )

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    train_records = []
    validation_records = []
    test_records = []

    rng = np.random.default_rng(seed)

    for part in PARTS:

        # Official training images
        records = collect_records(part, "train_data")

        # Deterministic random split
        indices = rng.permutation(len(records))

        validation_count = max(
            1,
            int(round(len(records) * validation_fraction))
        )

        validation_indices = set(
            indices[:validation_count].tolist()
        )

        for index, record in enumerate(records):
            if index in validation_indices:
                validation_records.append(record)
            else:
                train_records.append(record)

        # Official test images remain untouched
        test_records.extend(
            collect_records(part, "test_data")
        )

    # Build PyTorch datasets
    train_dataset = ShanghaiTechDataset(train_records)
    validation_dataset = ShanghaiTechDataset(validation_records)
    test_dataset = ShanghaiTechDataset(test_records)

    # Build DataLoaders
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, validation_loader, test_loader


# --------------------------------------------------
# 5. Test the DataLoaders
# --------------------------------------------------

if __name__ == "__main__":

    train_loader, validation_loader, test_loader = (
        create_dataloaders()
    )

    loaders = {
        "TRAIN": train_loader,
        "VALIDATION": validation_loader,
        "TEST": test_loader
    }

    print("\nSHANGHAITECH DATASET SUMMARY")
    print("=" * 45)

    for name, loader in loaders.items():

        print(f"\n{name}")
        print(f"Number of images: {len(loader.dataset)}")

        # Load one sample
        batch = next(iter(loader))

        image = batch["image"]
        density = batch["density"]

        print(f"Image shape: {tuple(image.shape)}")
        print(f"Density shape: {tuple(density.shape)}")

        print(f"Density map sum: {density.sum().item():.4f}")
        print(f"Estimated ground-truth count: {batch['count'][0].item():.4f}")

        print(f"Dataset part: {batch['part'][0]}")
        print(f"Image ID: {batch['image_id'][0]}")

    print("\nSUCCESS: All DataLoaders initialized correctly.")