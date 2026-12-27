
from pathlib import Path
import zipfile

ROOT = Path.cwd()
RAW_DIR = ROOT / "data" / "raw" / "CrowdHuman"
OUTPUT_DIR = ROOT / "data" / "processed" / "CrowdHuman"

extraction_tasks = [
    ("CrowdHuman_train01.zip", OUTPUT_DIR / "images" / "train"),
    ("CrowdHuman_train02.zip", OUTPUT_DIR / "images" / "train"),
    ("CrowdHuman_train03.zip", OUTPUT_DIR / "images" / "train"),
    ("CrowdHuman_val.zip", OUTPUT_DIR / "images" / "val"),
]

for archive_name, destination in extraction_tasks:
    archive_path = RAW_DIR / archive_name

    if not archive_path.exists():
        raise FileNotFoundError(archive_path)

    destination.mkdir(parents=True, exist_ok=True)

    print(f"\nExtracting: {archive_name}")

    with zipfile.ZipFile(archive_path, "r") as zip_file:
        zip_file.extractall(destination)

    print(f"Extracted to: {destination}")

# Copy annotation files
annotation_dir = OUTPUT_DIR / "annotations"
annotation_dir.mkdir(parents=True, exist_ok=True)

for filename in ["annotation_train.odgt", "annotation_val.odgt"]:
    source = RAW_DIR / filename
    destination = annotation_dir / filename

    if not source.exists():
        raise FileNotFoundError(source)

    destination.write_bytes(source.read_bytes())
    print(f"Copied annotation: {filename}")

print("\nCROWDHUMAN EXTRACTION COMPLETED")
