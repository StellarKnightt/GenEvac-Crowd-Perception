
from pathlib import Path
import zipfile

ROOT = Path.cwd()
DATASET_DIR = ROOT / "data" / "raw" / "CrowdHuman"

archives = sorted(DATASET_DIR.glob("*.zip"))

if not archives:
    raise FileNotFoundError("No ZIP archives found!")

print("CROWDHUMAN ARCHIVE VERIFICATION")
print("-" * 45)

for archive in archives:
    print(f"\nChecking: {archive.name}")

    try:
        with zipfile.ZipFile(archive, "r") as zip_file:
            bad_file = zip_file.testzip()

            if bad_file is None:
                print("Status: VALID")
            else:
                print(f"Status: CORRUPTED | First bad file: {bad_file}")

    except zipfile.BadZipFile:
        print("Status: INVALID ZIP ARCHIVE")

print("\nVerification completed.")
