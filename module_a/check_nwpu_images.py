
from pathlib import Path

root = Path("data/raw//NWPU-Crowd")

# Search for JPEG images recursively
images = list(root.rglob("*.jpeg"))

print("Total JPEG images:", len(images))

if images:
    print("\nFirst 10 images:")
    for image in images[:10]:
        print(image.relative_to(root))
else:
    print("\nNo JPEG images found.")
