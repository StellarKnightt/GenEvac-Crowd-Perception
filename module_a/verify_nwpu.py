
import zipfile
from pathlib import Path

root = Path("data/raw//NWPU-Crowd")

for filename in ["jsons.zip", "mats.zip"]:
    archive_path = root / filename

    print(f"\nChecking: {filename}")

    with zipfile.ZipFile(archive_path, "r") as archive:
        print("Valid:", archive.testzip() is None)
        print("Total files:", len(archive.namelist()))
        print("First 10 entries:")

        for name in archive.namelist()[:10]:
            print(" ", name)
