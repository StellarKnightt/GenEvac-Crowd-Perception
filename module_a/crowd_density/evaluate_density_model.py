
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import get_dataset_records
from model import CrowdDensityNet
from patch_dataset import (
    CrowdEvaluationDataset,
    OUTPUT_SIZE,
    DOWNSAMPLE_FACTOR
)


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_WEIGHTS = (
    ROOT_DIR / "models" / "crowd_density_best.pth"
)

REPORT_DIR = (
    ROOT_DIR / "runs" / "module_a" / "crowd_density_evaluation"
)


# --------------------------------------------------
# Reconstruct a complete density map from tiles
# --------------------------------------------------

def reconstruct_density_map(
    tile_predictions,
    grid_rows,
    grid_cols,
    original_height,
    original_width
):
    """
    Reconstruct the complete downsampled density map
    from row-major tile predictions.

    Excludes output cells that belong entirely to
    the padded region.
    """

    expected_tiles = grid_rows * grid_cols

    if tile_predictions.shape[0] != expected_tiles:
        raise ValueError(
            f"Expected {expected_tiles} tiles, "
            f"received {tile_predictions.shape[0]}"
        )

    # Current shape:
    # (number_of_tiles, 1, 32, 32)

    tile_predictions = tile_predictions.reshape(
        grid_rows,
        grid_cols,
        1,
        OUTPUT_SIZE,
        OUTPUT_SIZE
    )

    # Arrange tiles into one complete density map.
    # Result:
    # (1, grid_rows * 32, grid_cols * 32)

    full_density = tile_predictions.permute(
        2, 0, 3, 1, 4
    ).contiguous()

    full_density = full_density.reshape(
        1,
        grid_rows * OUTPUT_SIZE,
        grid_cols * OUTPUT_SIZE
    )

    # Convert original dimensions into output-map dimensions.
    # Ceiling is important because partial edge cells
    # may still contain valid pixels and annotations.

    valid_height = (
        original_height + DOWNSAMPLE_FACTOR - 1
    ) // DOWNSAMPLE_FACTOR

    valid_width = (
        original_width + DOWNSAMPLE_FACTOR - 1
    ) // DOWNSAMPLE_FACTOR

    # Remove cells that belong entirely to padded regions.
    full_density = full_density[
        :,
        :valid_height,
        :valid_width
    ]

    return full_density


# --------------------------------------------------
# Predict the total count for one complete image
# --------------------------------------------------

def predict_image_count(
    model,
    batch,
    device,
    tile_batch_size=8
):

    # DataLoader batch size is 1.
    # Remove only the outer batch dimension.

    images = batch["images"][0]

    grid_rows = int(batch["grid_rows"].item())
    grid_cols = int(batch["grid_cols"].item())

    original_height = int(
        batch["original_height"].item()
    )

    original_width = int(
        batch["original_width"].item()
    )

    original_count = batch["original_count"].item()

    # Verify the ground-truth tile counts.
    target_count = batch["densities"].sum().item()

    if abs(original_count - target_count) > 0.001:
        raise ValueError(
            "Ground-truth count mismatch for "
            f"{batch['image_id'][0]}"
        )

    predicted_tiles = []

    # Process tiles in smaller batches to control GPU memory.
    for start in range(0, images.shape[0], tile_batch_size):

        image_batch = images[
            start:start + tile_batch_size
        ].to(device, non_blocking=True)

        predictions = model(image_batch)

        if predictions.shape[1:] != (
            1,
            OUTPUT_SIZE,
            OUTPUT_SIZE
        ):
            raise ValueError(
                f"Unexpected model output shape: "
                f"{tuple(predictions.shape)}"
            )

        if not torch.isfinite(predictions).all():
            raise ValueError(
                f"Non-finite prediction for "
                f"{batch['image_id'][0]}"
            )

        predicted_tiles.append(predictions)

    # Combine predictions from all tile batches.
    predicted_tiles = torch.cat(
        predicted_tiles,
        dim=0
    )

    # Reconstruct the complete image density map.
    full_density = reconstruct_density_map(
        predicted_tiles,
        grid_rows,
        grid_cols,
        original_height,
        original_width
    )

    # Total predicted people in the original image.
    predicted_count = full_density.sum().item()

    return predicted_count, original_count


# --------------------------------------------------
# Evaluate the complete validation dataset
# --------------------------------------------------

def evaluate_model(
    model,
    dataset,
    device,
    tile_batch_size=8
):

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    absolute_errors = []
    squared_errors = []
    image_results = []

    print("\nSTARTING EVALUATION")
    print("=" * 50)

    model.eval()

    with torch.inference_mode():

        for index, batch in enumerate(loader):

            predicted_count, actual_count = (
                predict_image_count(
                    model,
                    batch,
                    device,
                    tile_batch_size
                )
            )

            absolute_error = abs(
                predicted_count - actual_count
            )

            squared_error = (
                predicted_count - actual_count
            ) ** 2

            absolute_errors.append(absolute_error)
            squared_errors.append(squared_error)

            image_id = batch["image_id"][0]
            part = batch["part"][0]

            image_results.append({
                "image_id": image_id,
                "part": part,
                "actual_count": actual_count,
                "predicted_count": predicted_count,
                "absolute_error": absolute_error
            })

            if (index + 1) % 10 == 0:
                print(
                    f"Processed {index + 1}/"
                    f"{len(dataset)} images"
                )

    # Calculate image-level metrics.
    mae = float(np.mean(absolute_errors))

    rmse = float(
        np.sqrt(np.mean(squared_errors))
    )

    print("\nEVALUATION RESULTS")
    print("=" * 50)

    print("Images evaluated:", len(dataset))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    print("\nInterpretation:")
    print("MAE is the average absolute person-count error.")
    print("RMSE penalizes larger counting errors more heavily.")

    return {
        "images_evaluated": len(dataset),
        "mae": mae,
        "rmse": rmse,
        "per_image_results": image_results
    }


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the crowd density model."
    )

    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Path to the trained model checkpoint."
    )

    parser.add_argument(
        "--tile-batch-size",
        type=int,
        default=8,
        help="Number of image tiles processed together."
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Test the evaluation pipeline using an "
            "untrained randomly initialized model."
        )
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Maximum validation images to evaluate."
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="Dataset split to evaluate."
    )

    args = parser.parse_args()

    if args.tile_batch_size < 1:
        parser.error("--tile-batch-size must be at least 1.")

    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be at least 1.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nCROWD DENSITY EVALUATION")
    print("=" * 50)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Initialize the architecture.
    model = CrowdDensityNet().to(device)

    if args.smoke_test:

        # Random initialization is used only to verify
        # that the evaluation pipeline executes correctly.

        torch.manual_seed(42)

        model = CrowdDensityNet().to(device)

        print("\nWARNING: Using an UNTRAINED model.")
        print("Metrics from this run are not meaningful.")

        max_images = (
            args.max_images
            if args.max_images is not None
            else 3
        )

        report_name = "validation_smoke_test.json"

        model_description = "Untrained random initialization"

    else:

        # A trained checkpoint is required for real evaluation.
        if not args.weights.exists():
            raise FileNotFoundError(
                f"\nModel checkpoint not found:\n"
                f"{args.weights}\n\n"
                "Train the model first, or use --smoke-test "
                "to verify the evaluation pipeline."
            )

        checkpoint = torch.load(
            args.weights,
            map_location=device,
            weights_only=True
        )

        # Support either a complete training checkpoint
        # or a directly saved model state dictionary.
        if isinstance(checkpoint, dict) and (
            "model_state_dict" in checkpoint
        ):
            state_dict = checkpoint["model_state_dict"]

        elif isinstance(checkpoint, dict) and (
            "state_dict" in checkpoint
        ):
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

        model.load_state_dict(
            state_dict,
            strict=True
        )

        print("Loaded checkpoint:", args.weights)

        max_images = args.max_images

        report_name = f"{args.split}_results.json"

        model_description = str(args.weights)

    # Select the requested dataset split.

    train_records, validation_records, test_records = (
        get_dataset_records()
    )

    if args.split == "validation":
        selected_records = validation_records
    else:
        selected_records = test_records

    if max_images is not None:
        selected_records = selected_records[:max_images]

    print(
        f"{args.split.capitalize()} images:",
        len(selected_records)
    )

    print("Tile batch size:", args.tile_batch_size)

    evaluation_dataset = CrowdEvaluationDataset(
        selected_records
    )

    # Run evaluation.
    results = evaluate_model(
        model,
        evaluation_dataset,
        device,
        tile_batch_size=args.tile_batch_size
    )

    # Save report.
    report = {
        "model": model_description,
        "split": args.split,
        "tile_batch_size": args.tile_batch_size,
        "results": results
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = REPORT_DIR / report_name

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nReport saved to:")
    print(report_path)

    print("\nSUCCESS: Evaluation pipeline completed.")


if __name__ == "__main__":
    main()
