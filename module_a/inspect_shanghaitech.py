
from pathlib import Path
from scipy.io import loadmat

DATASET_ROOT = Path("data/raw/ShanghaiTech_Crowd_Counting_Dataset")

parts = ["part_A_final", "part_B_final"]

for part in parts:
    print(f"\n{'=' * 55}")
    print(f"DATASET: {part}")
    print("=" * 55)

    for split in ["train_data", "test_data"]:
        split_path = DATASET_ROOT / part / split

        image_dir = split_path / "images"
        gt_dir = split_path / "ground_truth"

        images = list(image_dir.glob("*"))
        annotations = list(gt_dir.glob("*.mat"))

        print(f"\nSplit: {split}")
        print(f"Images: {len(images)}")
        print(f"Annotations: {len(annotations)}")

        if annotations:
            sample_file = annotations[0]
            mat_data = loadmat(sample_file)

            print(f"Sample annotation: {sample_file.name}")
            print(f"MAT keys: {list(mat_data.keys())}")

            image_info = mat_data["image_info"]

            print(f"image_info shape: {image_info.shape}")
            print(f"image_info type: {type(image_info)}")

            points = image_info[0, 0][0, 0][0]

            print(f"Head annotation points shape: {points.shape}")
            print(f"Number of annotated heads: {len(points)}")
            print(f"First 5 points:\n{points[:5]}")
