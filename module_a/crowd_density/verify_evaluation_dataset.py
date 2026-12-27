
import torch
from torch.utils.data import DataLoader

from dataset import get_dataset_records
from patch_dataset import CrowdEvaluationDataset


def verify_split(name, records):

    dataset = CrowdEvaluationDataset(records)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    total_images = 0
    total_tiles = 0
    count_errors = 0
    max_count_error = 0.0

    for batch in loader:

        images = batch["images"]
        densities = batch["densities"]

        original_count = batch["original_count"].item()
        tiled_count = densities.sum().item()

        tile_count = images.shape[1]

        error = abs(original_count - tiled_count)

        total_images += 1
        total_tiles += tile_count
        max_count_error = max(max_count_error, error)

        if error > 0.001:
            count_errors += 1
            print(
                "COUNT ERROR:",
                batch["image_id"][0],
                original_count,
                tiled_count
            )

        assert images.shape[0] == 1
        assert images.shape[2:] == (3, 256, 256)

        assert densities.shape[0] == 1
        assert densities.shape[2:] == (1, 32, 32)

        assert torch.isfinite(images).all()
        assert torch.isfinite(densities).all()
        assert torch.all(densities >= 0)

        assert tile_count == (
            batch["grid_rows"].item()
            * batch["grid_cols"].item()
        )

    print(f"\n{name}")
    print("=" * 45)
    print("Images verified:", total_images)
    print("Total tiles:", total_tiles)
    print("Count errors:", count_errors)
    print("Maximum count error:", max_count_error)

    return total_images, total_tiles, count_errors


if __name__ == "__main__":

    _, validation_records, test_records = (
        get_dataset_records()
    )

    print("\nCROWD EVALUATION DATASET VERIFICATION")
    print("=" * 50)

    val_results = verify_split(
        "VALIDATION",
        validation_records
    )

    test_results = verify_split(
        "TEST",
        test_records
    )

    assert val_results[2] == 0
    assert test_results[2] == 0

    print("\nSUCCESS: Evaluation dataset verified.")
