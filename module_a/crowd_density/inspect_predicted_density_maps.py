
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from dataset import get_dataset_records
from model import CrowdDensityNet
from patch_dataset import CrowdEvaluationDataset, OUTPUT_SIZE

from evaluate_density_model import reconstruct_density_map


ROOT_DIR = Path(__file__).resolve().parents[2]

WEIGHTS_PATH = ROOT_DIR / "models" / "crowd_density_best.pth"

OUTPUT_DIR = (
    ROOT_DIR
    / "runs"
    / "module_a"
    / "crowd_density_evaluation"
    / "density_map_inspection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Images selected from the worst-case error analysis.
TARGET_IMAGES = [
    ("part_B_final", "IMG_17"),
    ("part_A_final", "IMG_104"),
    ("part_A_final", "IMG_165"),
]

TILE_BATCH_SIZE = 8


def load_model(device):

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(WEIGHTS_PATH)

    checkpoint = torch.load(
        WEIGHTS_PATH,
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model = CrowdDensityNet().to(device)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model


def reconstruct_original_image(
    image_tiles,
    grid_rows,
    grid_cols,
    original_height,
    original_width
):
    """
    Reconstruct the original RGB image from its
    non-overlapping 256x256 tiles.
    """

    patch_size = image_tiles.shape[-1]

    full_image = image_tiles.reshape(
        grid_rows,
        grid_cols,
        3,
        patch_size,
        patch_size
    )

    full_image = full_image.permute(
        2, 0, 3, 1, 4
    ).contiguous()

    full_image = full_image.reshape(
        3,
        grid_rows * patch_size,
        grid_cols * patch_size
    )

    full_image = full_image[
        :,
        :original_height,
        :original_width
    ]

    return full_image.permute(1, 2, 0).cpu().numpy()


def generate_density_maps(model, batch, device):

    images = batch["images"][0]
    target_tiles = batch["densities"][0]

    grid_rows = int(batch["grid_rows"].item())
    grid_cols = int(batch["grid_cols"].item())

    original_height = int(
        batch["original_height"].item()
    )

    original_width = int(
        batch["original_width"].item()
    )

    # Generate predicted density maps tile by tile.
    predicted_tiles = []

    with torch.inference_mode():

        for start in range(
            0, images.shape[0], TILE_BATCH_SIZE
        ):

            image_batch = images[
                start:start + TILE_BATCH_SIZE
            ].to(device)

            predictions = model(image_batch)

            if predictions.shape[1:] != (
                1, OUTPUT_SIZE, OUTPUT_SIZE
            ):
                raise ValueError(
                    f"Unexpected output shape: {predictions.shape}"
                )

            predicted_tiles.append(predictions.cpu())

    predicted_tiles = torch.cat(
        predicted_tiles,
        dim=0
    )

    # Reconstruct complete ground-truth and predicted maps.
    target_map = reconstruct_density_map(
        target_tiles,
        grid_rows,
        grid_cols,
        original_height,
        original_width
    )

    predicted_map = reconstruct_density_map(
        predicted_tiles,
        grid_rows,
        grid_cols,
        original_height,
        original_width
    )

    original_image = reconstruct_original_image(
        images,
        grid_rows,
        grid_cols,
        original_height,
        original_width
    )

    return (
        original_image,
        target_map.squeeze().numpy(),
        predicted_map.squeeze().numpy()
    )


def visualize_image(
    model,
    record,
    device
):

    dataset = CrowdEvaluationDataset([record])

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    batch = next(iter(loader))

    image_id = batch["image_id"][0]
    part = batch["part"][0]

    actual_count = float(
        batch["original_count"].item()
    )

    original_image, target_map, predicted_map = (
        generate_density_maps(
            model,
            batch,
            device
        )
    )

    predicted_count = float(predicted_map.sum())

    absolute_error = abs(
        predicted_count - actual_count
    )

    # Use a shared intensity scale for both density maps.
    vmax = max(
        float(target_map.max()),
        float(predicted_map.max()),
        1e-8
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6)
    )

    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    target_plot = axes[1].imshow(
        target_map,
        cmap="inferno",
        vmin=0,
        vmax=vmax
    )

    axes[1].set_title(
        f"Ground Truth Density\n"
        f"Count: {actual_count:.1f}"
    )

    axes[1].axis("off")

    predicted_plot = axes[2].imshow(
        predicted_map,
        cmap="inferno",
        vmin=0,
        vmax=vmax
    )

    axes[2].set_title(
        f"Predicted Density\n"
        f"Count: {predicted_count:.1f}"
    )

    axes[2].axis("off")

    fig.colorbar(
        target_plot,
        ax=axes[1],
        fraction=0.046,
        pad=0.04
    )

    fig.colorbar(
        predicted_plot,
        ax=axes[2],
        fraction=0.046,
        pad=0.04
    )

    fig.suptitle(
        f"{part} / {image_id}\n"
        f"Absolute Counting Error: {absolute_error:.2f}",
        fontsize=13
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{part}_{image_id}.png"

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\n{part} / {image_id}")
    print("Actual count:", round(actual_count, 2))
    print("Predicted count:", round(predicted_count, 2))
    print("Absolute error:", round(absolute_error, 2))
    print("Saved:", output_path)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("DEVICE:", device)

    model = load_model(device)

    _, _, test_records = get_dataset_records()

    print("Test records:", len(test_records))

    for part, image_id in TARGET_IMAGES:

        matching_records = [
            record for record in test_records
            if record["part"] == part
            and record["image_id"] == image_id
        ]

        if len(matching_records) != 1:
            raise ValueError(
                f"Expected one record for {part}/{image_id}, "
                f"found {len(matching_records)}"
            )

        visualize_image(
            model,
            matching_records[0],
            device
        )

    print("\nSUCCESS: Density map inspection completed.")


if __name__ == "__main__":
    main()
