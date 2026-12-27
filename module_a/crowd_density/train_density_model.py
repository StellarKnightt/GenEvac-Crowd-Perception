
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from dataset import get_dataset_records
from model import CrowdDensityNet
from patch_dataset import (
    CrowdPatchDataset,
    CrowdEvaluationDataset
)
from evaluate_density_model import evaluate_model
import torch.nn.functional as F


# --------------------------------------------------
# Project paths
# --------------------------------------------------
COUNT_LOSS_WEIGHT = 0.05
ROOT_DIR = Path(__file__).resolve().parents[2]

MODELS_DIR = ROOT_DIR / "models"

OUTPUT_DIR = (
    ROOT_DIR / "runs" / "module_a" / "crowd_density_training"
)

 
# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# One training epoch
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_index, batch in enumerate(loader, start=1):

        images = batch["image"].to(
            device,
            non_blocking=True
        )

        targets = batch["density"].to(
            device,
            non_blocking=True
        )

        # Clear gradients from the previous iteration.
        optimizer.zero_grad(set_to_none=True)

        # Forward pass.
        predictions = model(images)

        if predictions.shape != targets.shape:
            raise ValueError(
                f"Prediction shape {predictions.shape} "
                f"does not match target shape {targets.shape}"
            )

        # Calculate density-map regression loss.
        # 1. Pixel-level density-map loss
        density_loss = criterion(predictions, targets)

        # 2. Calculate total predicted and actual people per patch
        predicted_counts = predictions.sum(dim=(1, 2, 3))
        target_counts = targets.sum(dim=(1, 2, 3))

        # 3. Compare logarithmic counts
        count_loss = F.smooth_l1_loss(
            torch.log1p(predicted_counts),
            torch.log1p(target_counts)
        )

        # 4. Combined training loss
        loss = density_loss + COUNT_LOSS_WEIGHT * count_loss
        # Temporary diagnostic: inspect the first training batch.
        if batch_index == 1:
            print("\nLOSS DIAGNOSTICS")
            print("------------------------------")
            print(f"Density loss: {density_loss.item():.8f}")
            print(f"Count loss: {count_loss.item():.8f}")
            print(
                f"Weighted count loss: "
                f"{(COUNT_LOSS_WEIGHT * count_loss).item():.8f}"
            )
            print(f"Combined loss: {loss.item():.8f}")

            print("\nCOUNT DIAGNOSTICS")
            print("------------------------------")
            print(
                f"Predicted counts: "
                f"{predicted_counts.detach().cpu().numpy()}"
            )
            print(
                f"Actual counts: "
                f"{target_counts.detach().cpu().numpy()}"
            )

        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                f"Invalid training loss: {loss.item()}"
            )

        # Backpropagation.
        loss.backward()
        if batch_index == 1:
            print("\nGRADIENT DIAGNOSTICS")
            print("------------------------------")

            output_grad = model.output_layer.weight.grad

            if output_grad is not None:
                print(
                    f"Output layer gradient mean: "
                    f"{output_grad.abs().mean().item():.10f}"
                )
                print(
                    f"Output layer gradient max: "
                    f"{output_grad.abs().max().item():.10f}"
                )
            else:
                print("Output layer gradient: None")

        # Prevent unusually large gradients.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        # Update model parameters.
        optimizer.step()

        batch_samples = images.size(0)

        total_loss += loss.item() * batch_samples
        total_samples += batch_samples

        if (
            batch_index % 50 == 0
            or batch_index == len(loader)
        ):
            print(
                f"Batch {batch_index}/{len(loader)} "
                f"| Loss: {loss.item():.6f}"
            )

    average_loss = total_loss / total_samples

    return average_loss


# --------------------------------------------------
# Save training history
# --------------------------------------------------

def save_history(history, path):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )


# --------------------------------------------------
# Main training function
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train the crowd density estimation model."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--patches-per-image",
        type=int,
        default=4
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=12
    )

    parser.add_argument(
        "--tile-batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a small training test instead of full training."
    )

    args = parser.parse_args()

    # Validate arguments.
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    if args.patches_per_image < 1:
        parser.error("--patches-per-image must be at least 1.")

    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")

    if args.patience < 1:
        parser.error("--patience must be at least 1.")

    if args.tile_batch_size < 1:
        parser.error("--tile-batch-size must be at least 1.")

    # Smoke-test configuration.
    if args.smoke_test:
        args.epochs = 1

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nCROWD DENSITY MODEL TRAINING")
    print("=" * 50)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------
    # Load centralized dataset splits
    # --------------------------------------------------

    train_records, validation_records, _ = (
        get_dataset_records()
    )

    # --------------------------------------------------
    # Create training dataset
    # --------------------------------------------------

    train_dataset = CrowdPatchDataset(
        train_records,
        patches_per_image=args.patches_per_image,
        seed=args.seed,
        randomize_each_epoch=True
    )

    print("\nTRAINING DATA")
    print("=" * 40)

    print("Training images:", len(train_records))
    print("Patches per image:", args.patches_per_image)
    print("Total training patches:", len(train_dataset))

    # --------------------------------------------------
    # Create validation dataset
    # --------------------------------------------------

    if args.smoke_test:

        # Use a small subset only to verify the pipeline.
        train_subset = Subset(
            train_dataset,
            range(min(32, len(train_dataset)))
        )

        validation_records = validation_records[:3]

        print("\nSMOKE TEST ENABLED")
        print("Training patches:", len(train_subset))
        print("Validation images:", len(validation_records))

    else:
        train_subset = train_dataset

        print("\nValidation images:", len(validation_records))

    validation_dataset = CrowdEvaluationDataset(
        validation_records
    )

    # --------------------------------------------------
    # Create DataLoaders
    # --------------------------------------------------

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=generator
    )

    # --------------------------------------------------
    # Initialize model
    # --------------------------------------------------

    model = CrowdDensityNet().to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nMODEL")
    print("=" * 40)

    print("Architecture: CrowdDensityNet")
    print("Parameters:", f"{total_parameters:,}")
    print("Input: 3 x 256 x 256")
    print("Output: 1 x 32 x 32")

    # --------------------------------------------------
    # Loss and optimizer
    # --------------------------------------------------

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-6
    )

    # --------------------------------------------------
    # Checkpoint and report paths
    # --------------------------------------------------

    if args.smoke_test:

        checkpoint_dir = OUTPUT_DIR / "smoke_test"

        best_model_path = (
            checkpoint_dir / "crowd_density_smoke_best.pth"
        )

        last_model_path = (
            checkpoint_dir / "crowd_density_smoke_last.pth"
        )

    else:

        checkpoint_dir = MODELS_DIR

        best_model_path = (
            MODELS_DIR / "crowd_density_best.pth"
        )

        last_model_path = (
            MODELS_DIR / "crowd_density_last.pth"
        )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    history_path = (
        checkpoint_dir / "training_history.json"
    )

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    best_val_mae = float("inf")
    epochs_without_improvement = 0

    history = []

    print("\nSTARTING TRAINING")
    print("=" * 50)

    for epoch in range(1, args.epochs + 1):

        print(f"\nEPOCH {epoch}/{args.epochs}")
        print("-" * 50)

        # Generate new reproducible random crops for this epoch.
        train_dataset.set_epoch(epoch - 1)

        # Training.
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        print("\nTraining loss:", round(train_loss, 6))

        # Full-image validation.
        validation_results = evaluate_model(
            model,
            validation_dataset,
            device,
            tile_batch_size=args.tile_batch_size
        )

        val_mae = validation_results["mae"]
        val_rmse = validation_results["rmse"]

        # Adjust learning rate based on validation MAE.
        scheduler.step(val_mae)

        current_lr = optimizer.param_groups[0]["lr"]

        print("\nEPOCH SUMMARY")
        print("=" * 40)

        print("Epoch:", epoch)
        print("Training loss:", round(train_loss, 6))
        print("Validation MAE:", round(val_mae, 4))
        print("Validation RMSE:", round(val_rmse, 4))
        print("Learning rate:", current_lr)

        # Check whether validation MAE improved.
        improved = val_mae < best_val_mae

        if improved:

            best_val_mae = val_mae
            epochs_without_improvement = 0

            print("\nNew best validation MAE!")

        else:

            epochs_without_improvement += 1

            print(
                "\nNo improvement for",
                epochs_without_improvement,
                "epoch(s)."
            )

        # Prepare checkpoint.
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_mae": best_val_mae,
            "train_loss": train_loss,
            "val_mae": val_mae,
            "val_rmse": val_rmse,
            "config": {
                "batch_size": args.batch_size,
                "patches_per_image": args.patches_per_image,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "count_loss_weight": COUNT_LOSS_WEIGHT,
                "seed": args.seed
            }
        }

        # Always save the latest model.
        torch.save(
            checkpoint,
            last_model_path
        )

        # Save the best model separately.
        if improved:

            torch.save(
                checkpoint,
                best_model_path
            )

        # Record epoch history.
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae": val_mae,
            "val_rmse": val_rmse,
            "learning_rate": current_lr,
            "best_val_mae": best_val_mae
        })

        save_history(
            history,
            history_path
        )

        # Early stopping.
        if epochs_without_improvement >= args.patience:

            print("\nEARLY STOPPING")
            print(
                f"Validation MAE did not improve for "
                f"{args.patience} consecutive epochs."
            )

            break

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\nTRAINING COMPLETED")
    print("=" * 50)

    print("Epochs completed:", len(history))
    print("Best validation MAE:", round(best_val_mae, 4))

    print("\nBest model saved to:")
    print(best_model_path)

    print("\nLatest model saved to:")
    print(last_model_path)

    print("\nTraining history saved to:")
    print(history_path)

    print("\nSUCCESS: Training pipeline completed.")


if __name__ == "__main__":
    main()
