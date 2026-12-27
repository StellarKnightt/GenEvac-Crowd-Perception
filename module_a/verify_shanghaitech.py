
from pathlib import Path

root = Path("data/raw/ShanghaiTech_Crowd_Counting_Dataset")

parts = ["part_A_final", "part_B_final"]
splits = ["train_data", "test_data"]

for part in parts:
    for split in splits:
        base = root / part / split

        images = list((base / "images").glob("*.jpg"))
        annotations = list((base / "ground_truth").glob("*.mat"))

        print(f"\n{part} | {split}")
        print(f"Images: {len(images)}")
        print(f"Annotations: {len(annotations)}")
