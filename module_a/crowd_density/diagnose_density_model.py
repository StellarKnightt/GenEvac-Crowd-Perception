
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import get_dataset_records
from model import CrowdDensityNet
from patch_dataset import CrowdEvaluationDataset
from evaluate_density_model import reconstruct_density_map
import argparse

parser = argparse.ArgumentParser(description="Diagnose crowd density model")
parser.add_argument(
    "--checkpoint",
    type=str,
    default="models/crowd_density_best.pth",
    help="Path to the model checkpoint"
)

args = parser.parse_args()
WEIGHTS = args.checkpoint

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load the best checkpoint.
    model = CrowdDensityNet().to(device)

    print("Loading checkpoint:", WEIGHTS)
    checkpoint = torch.load(
        WEIGHTS,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nMODEL DIAGNOSTICS")
    print("=" * 50)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Best validation MAE:", checkpoint["best_val_mae"])
    print("Device:", device)

    # Load the complete validation dataset.
    _, validation_records, _ = get_dataset_records()

    dataset = CrowdEvaluationDataset(validation_records)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    actual_counts = []
    predicted_counts = []

    prediction_min = float("inf")
    prediction_max = float("-inf")
    prediction_sum = 0.0
    prediction_pixels = 0

    target_sum = 0.0
    target_pixels = 0

    with torch.inference_mode():

        for index, batch in enumerate(loader):

            images = batch["images"][0].to(device)

            predictions = []

            # Process all tiles belonging to this image.
            for start in range(0, images.shape[0], 8):

                image_batch = images[start:start + 8]

                output = model(image_batch)

                predictions.append(output)

            predictions = torch.cat(predictions, dim=0)

            # Reconstruct the complete predicted density map.
            full_density = reconstruct_density_map(
                predictions,
                int(batch["grid_rows"].item()),
                int(batch["grid_cols"].item()),
                int(batch["original_height"].item()),
                int(batch["original_width"].item())
            )

            predicted_count = full_density.sum().item()
            actual_count = batch["original_count"].item()

            actual_counts.append(actual_count)
            predicted_counts.append(predicted_count)

            prediction_min = min(
                prediction_min,
                predictions.min().item()
            )

            prediction_max = max(
                prediction_max,
                predictions.max().item()
            )

            prediction_sum += predictions.sum().item()
            prediction_pixels += predictions.numel()

            targets = batch["densities"]

            target_sum += targets.sum().item()
            target_pixels += targets.numel()

            if (index + 1) % 25 == 0:
                print(
                    f"Processed {index + 1}/{len(dataset)} images"
                )

    actual = np.array(actual_counts)
    predicted = np.array(predicted_counts)

    errors = np.abs(actual - predicted)

    # Baseline: predict zero people in every image.
    zero_baseline_mae = np.mean(actual)

    model_mae = np.mean(errors)

    correlation = np.corrcoef(
        actual,
        predicted
    )[0, 1]

    print("\nCOUNTING DIAGNOSTICS")
    print("=" * 50)

    print("Validation images:", len(dataset))

    print("\nActual person counts:")
    print("Mean:", round(actual.mean(), 4))
    print("Median:", round(np.median(actual), 4))
    print("Minimum:", round(actual.min(), 4))
    print("Maximum:", round(actual.max(), 4))

    print("\nPredicted person counts:")
    print("Mean:", round(predicted.mean(), 4))
    print("Median:", round(np.median(predicted), 4))
    print("Minimum:", round(predicted.min(), 4))
    print("Maximum:", round(predicted.max(), 4))

    print("\nDensity-map values:")
    print("Prediction minimum:", prediction_min)
    print("Prediction maximum:", prediction_max)
    print(
        "Mean predicted pixel value:",
        prediction_sum / prediction_pixels
    )

    print(
        "Mean target pixel value:",
        target_sum / target_pixels
    )

    print("\nMODEL COMPARISON")
    print("=" * 50)

    print("Zero-prediction baseline MAE:",
          round(zero_baseline_mae, 4))

    print("Trained model MAE:",
          round(model_mae, 4))

    print("Count correlation:",
          round(float(correlation), 4))

    print("\nPREDICTION SAMPLES")
    print("=" * 50)

    for index in range(min(10, len(actual))):

        print(
            f"Image {index + 1}: "
            f"Actual={actual[index]:.2f}, "
            f"Predicted={predicted[index]:.2f}, "
            f"Error={errors[index]:.2f}"
        )

    print("\nDIAGNOSTICS COMPLETED.")


if __name__ == "__main__":
    main()
