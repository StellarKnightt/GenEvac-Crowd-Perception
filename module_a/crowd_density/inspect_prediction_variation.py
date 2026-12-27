
from pathlib import Path

import torch
import numpy as np

from model import CrowdDensityNet
from patch_dataset import CrowdPatchDataset
from dataset import get_dataset_records


ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    ROOT
    / "runs/module_a/crowd_density_training/smoke_test/"
    / "crowd_density_smoke_best.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model = CrowdDensityNet().to(DEVICE)

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint)
    )

    model.load_state_dict(state_dict)
    model.eval()

    train_records, _, _ = get_dataset_records()

    dataset = CrowdPatchDataset(
        records=train_records,
        patches_per_image=4,
        seed=42,
        randomize_each_epoch=False
    )

    print("\nPREDICTION VARIATION TEST")
    print("=" * 50)

    with torch.no_grad():

        for index in range(min(12, len(dataset))):

            sample = dataset[index]

            image = sample["image"].unsqueeze(0).to(DEVICE)
            target = sample["density"]

            prediction = model(image).squeeze(0).squeeze(0)

            predicted_count = prediction.sum().item()
            actual_count = target.sum().item()

            pred_std = prediction.std().item()
            pred_mean = prediction.mean().item()

            print(
                f"Patch {index + 1:02d} | "
                f"Actual: {actual_count:8.2f} | "
                f"Predicted: {predicted_count:8.2f} | "
                f"Pixel mean: {pred_mean:.6f} | "
                f"Pixel std: {pred_std:.8f}"
            )

    print("\nTEST COMPLETED")


if __name__ == "__main__":
    main()
