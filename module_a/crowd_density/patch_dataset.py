
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from dataset import get_dataset_records


PATCH_SIZE = 256
OUTPUT_SIZE = 32
DOWNSAMPLE_FACTOR = PATCH_SIZE // OUTPUT_SIZE


class CrowdPatchDataset(Dataset):

    def __init__(
        self,
        records,
        patches_per_image=4,
        seed=42,
        randomize_each_epoch=True
    ):
        self.records = records
        self.patches_per_image = patches_per_image
        self.seed     = seed
        self.randomize_each_epoch = randomize_each_epoch

        # Training epoch, initially zero
        self.epoch = 0

        self.samples = []

        for record_index in range(len(records)):
            for patch_index in range(patches_per_image):
                self.samples.append((record_index, patch_index))

    def __len__(self):
        return len(self.samples)
    
    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):

        record_index, patch_index = self.samples[index]
        record = self.records[record_index]

        # Load RGB image
        image = cv2.imread(str(record["image_path"]))

        if image is None:
            raise RuntimeError(
                f"Could not read {record['image_path']}"
            )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load ground-truth density map
        density = np.load(record["density_path"]).astype(np.float32)

        if density.shape != image.shape[:2]:
            raise ValueError(
                f"Image/map mismatch: {record['image_id']}"
            )

        height, width = density.shape

        # Pad small images to at least PATCH_SIZE
        pad_height = max(0, PATCH_SIZE - height)
        pad_width = max(0, PATCH_SIZE - width)

        image = cv2.copyMakeBorder(
            image,
            0,
            pad_height,
            0,
            pad_width,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

        density = np.pad(
            density,
            ((0, pad_height), (0, pad_width)),
            mode="constant"
        )

        padded_height, padded_width = density.shape

        # Generate random crops based on the current epoch
        # Generate reproducible but epoch-dependent random crops
        if self.randomize_each_epoch:
            seed_values = [
                self.seed,
                self.epoch,
                record_index,
                patch_index
            ]
        else:
            # Keep crops fixed for validation/testing
            seed_values = [
                self.seed,
                record_index,
                patch_index
            ]

        rng = np.random.default_rng(
            np.random.SeedSequence(seed_values)
        )

        top = rng.integers(
            0, padded_height - PATCH_SIZE + 1
        )

        left = rng.integers(
            0, padded_width - PATCH_SIZE + 1
        )
        image_patch = image[
            top:top + PATCH_SIZE,
            left:left + PATCH_SIZE
        ]
        density_patch = density[
            top:top + PATCH_SIZE,
            left:left + PATCH_SIZE
        ]

        # Convert image to normalized tensor
        image_patch = image_patch.astype(np.float32) / 255.0

        image_tensor = torch.from_numpy(
            image_patch
        ).permute(2, 0, 1).contiguous()

        # Convert density map to tensor
        density_tensor = torch.from_numpy(
            density_patch.copy()
        ).unsqueeze(0)

        # Count-preserving downsampling:
        # Sum each non-overlapping 8x8 block.
        target_density = F.avg_pool2d(
            density_tensor.unsqueeze(0),
            kernel_size=DOWNSAMPLE_FACTOR,
            stride=DOWNSAMPLE_FACTOR
        ) * (DOWNSAMPLE_FACTOR ** 2)

        target_density = target_density.squeeze(0)

        return {
            "image": image_tensor,
            "density": target_density,
            "count": target_density.sum(),
            "part": record["part"],
            "image_id": record["image_id"],
            "patch_index": patch_index
        }


class CrowdEvaluationDataset(Dataset):
    """
    Evaluation dataset that divides each complete image into
    non-overlapping 256x256 tiles.

    Unlike CrowdPatchDataset, this class does not use random crops.
    Every pixel of the original image is covered.
    """

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        # Load RGB image
        image = cv2.imread(str(record["image_path"]))

        if image is None:
            raise RuntimeError(
                f"Could not read {record['image_path']}"
            )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load ground-truth density map
        density = np.load(
            record["density_path"]
        ).astype(np.float32)

        if density.shape != image.shape[:2]:
            raise ValueError(
                f"Image/map mismatch: {record['image_id']}"
            )

        original_height, original_width = density.shape

        # Pad dimensions to multiples of PATCH_SIZE.
        # This ensures that the complete image can be tiled.
        padded_height = max(
            PATCH_SIZE,
            ((original_height + PATCH_SIZE - 1) // PATCH_SIZE)
            * PATCH_SIZE
        )

        padded_width = max(
            PATCH_SIZE,
            ((original_width + PATCH_SIZE - 1) // PATCH_SIZE)
            * PATCH_SIZE
        )

        pad_height = padded_height - original_height
        pad_width = padded_width - original_width

        image = cv2.copyMakeBorder(
            image,
            0,
            pad_height,
            0,
            pad_width,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

        density = np.pad(
            density,
            ((0, pad_height), (0, pad_width)),
            mode="constant"
        )

        # Calculate tile grid dimensions
        grid_rows = padded_height // PATCH_SIZE
        grid_cols = padded_width // PATCH_SIZE

        image_tiles = []
        density_tiles = []

        # Extract non-overlapping tiles
        for row in range(grid_rows):

            for col in range(grid_cols):

                top = row * PATCH_SIZE
                left = col * PATCH_SIZE

                image_patch = image[
                    top:top + PATCH_SIZE,
                    left:left + PATCH_SIZE
                ]

                density_patch = density[
                    top:top + PATCH_SIZE,
                    left:left + PATCH_SIZE
                ]

                # Convert image tile to normalized tensor
                image_patch = (
                    image_patch.astype(np.float32) / 255.0
                )

                image_tensor = torch.from_numpy(
                    image_patch
                ).permute(2, 0, 1).contiguous()

                # Convert density tile to tensor
                density_tensor = torch.from_numpy(
                    density_patch.copy()
                ).unsqueeze(0)

                # Count-preserving downsampling
                target_density = F.avg_pool2d(
                    density_tensor.unsqueeze(0),
                    kernel_size=DOWNSAMPLE_FACTOR,
                    stride=DOWNSAMPLE_FACTOR
                ) * (DOWNSAMPLE_FACTOR ** 2)

                target_density = target_density.squeeze(0)

                image_tiles.append(image_tensor)
                density_tiles.append(target_density)

        # Stack all tiles belonging to this image
        image_tiles = torch.stack(image_tiles)
        density_tiles = torch.stack(density_tiles)

        original_count = float(density.sum())

        # Verify that tiling has preserved the annotated count
        tiled_count = density_tiles.sum().item()

        if not np.isclose(
            original_count,
            tiled_count,
            rtol=1e-5,
            atol=1e-3
        ):
            raise ValueError(
                f"Count mismatch for {record['image_id']}: "
                f"original={original_count}, tiled={tiled_count}"
            )

        return {
            "images": image_tiles,
            "densities": density_tiles,
            "original_count": torch.tensor(
                original_count,
                dtype=torch.float32
            ),
            "original_height": original_height,
            "original_width": original_width,
            "padded_height": padded_height,
            "padded_width": padded_width,
            "grid_rows": grid_rows,
            "grid_cols": grid_cols,
            "part": record["part"],
            "image_id": record["image_id"]
        }

# --------------------------------------------------
# Build records for training
# --------------------------------------------------


def get_training_records(seed=42, validation_fraction=0.20):

    train_records, _, _ = get_dataset_records(
        validation_fraction=validation_fraction,
        seed=seed
    )

    return train_records



# --------------------------------------------------
# Test the patch dataset
# --------------------------------------------------

if __name__ == "__main__":

    records = get_training_records()

    dataset = CrowdPatchDataset(
        records,
        patches_per_image=4
    )

    print("\nCROWD PATCH DATASET TEST")
    print("=" * 45)

    print("Original training images:", len(records))
    print("Patches per image:", 4)
    print("Total generated samples:", len(dataset))

    for index in [0, len(dataset) // 2, len(dataset) - 1]:

        sample = dataset[index]

        image = sample["image"]
        density = sample["density"]

        print("\nSample:", index)
        print("Image ID:", sample["image_id"])
        print("Part:", sample["part"])
        print("Image shape:", tuple(image.shape))
        print("Density shape:", tuple(density.shape))
        print("Ground-truth count:", sample["count"].item())

        assert image.shape == (3, 256, 256)
        assert density.shape == (1, 32, 32)

        assert torch.isfinite(image).all()
        assert torch.isfinite(density).all()
        assert torch.all(density >= 0)

    print("\nSUCCESS: Patch dataset test completed.")
