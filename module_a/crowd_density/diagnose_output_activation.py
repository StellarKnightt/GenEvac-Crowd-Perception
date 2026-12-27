
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import get_dataset_records
from model import CrowdDensityNet
from patch_dataset import CrowdPatchDataset
import argparse


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    parser = argparse.ArgumentParser(
        description="Diagnose crowd density output activation"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/crowd_density_best.pth",
        help="Path to model checkpoint"
    )

    args = parser.parse_args()
    checkpoint_path = args.checkpoint

    print("Loading checkpoint:", checkpoint_path)

    print("\nOUTPUT ACTIVATION DIAGNOSTICS")
    print("=" * 50)

    # Load the existing best checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model = CrowdDensityNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Device:", device)

    # Load training records.
    train_records, _, _ = get_dataset_records()

    dataset = CrowdPatchDataset(
        train_records,
        patches_per_image=4,
        seed=42,
        randomize_each_epoch=True
    )

    dataset.set_epoch(0)

    # Select eight patches distributed across the dataset.
    indices = np.linspace(
        0,
        len(dataset) - 1,
        8,
        dtype=int
    ).tolist()

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    captured = {}

    # Capture raw output before the final activation.
    def capture_raw_output(module, inputs, output):
        captured["raw"] = output.detach()

    hook = model.output_layer.register_forward_hook(
        capture_raw_output
    )

    batch = next(iter(loader))

    images = batch["image"].to(device)
    targets = batch["density"].to(device)

    with torch.no_grad():
        predictions = model(images)

    hook.remove()

    raw = captured["raw"]

    print("\nRAW OUTPUT (BEFORE SOFTPLUS)")
    print("=" * 50)

    print("Minimum:", raw.min().item())
    print("Maximum:", raw.max().item())
    print("Mean:", raw.mean().item())

    print(
        "Negative values (%):",
        (raw < 0).float().mean().item() * 100
    )

    print(
        "Positive values (%):",
        (raw > 0).float().mean().item() * 100
    )

    print("\nOUTPUT AFTER RELU")
    print("=" * 50)

    print("Minimum:", predictions.min().item())
    print("Maximum:", predictions.max().item())
    print("Mean:", predictions.mean().item())

    print(
        "Zero values (%):",
        (predictions == 0).float().mean().item() * 100
    )

    print("\nCOUNT COMPARISON")
    print("=" * 50)

    for i in range(len(images)):

        actual = targets[i].sum().item()
        predicted = predictions[i].sum().item()

        print(
            f"Patch {i + 1}: "
            f"Actual={actual:.3f}, "
            f"Predicted={predicted:.3f}"
        )

    print("\nSUCCESS: Activation diagnostics completed.")


if __name__ == "__main__":
    main()
