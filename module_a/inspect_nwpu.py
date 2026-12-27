
from pathlib import Path

root = Path("data/raw/NWPU-Crowd")

# Inspect README
readme = root / "readme.md"

print("========== README ==========")
if readme.exists():
    print(readme.read_text(encoding="utf-8", errors="replace")[:6000])
else:
    print("README not found")

# Inspect dataset splits
for filename in ["train.txt", "val.txt", "test.txt"]:
    path = root / filename

    print(f"\n========== {filename} ==========")

    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        print("Total entries:", len(lines))
        print("First 10 entries:", lines[:10])
    else:
        print("File not found")
