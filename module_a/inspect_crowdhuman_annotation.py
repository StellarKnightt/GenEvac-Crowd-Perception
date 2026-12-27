from pathlib import Path
import json
import pprint

ROOT = Path.cwd()

ANNOTATION_FILE = (
    ROOT
    / "data"
    / "processed"
    / "CrowdHuman"
    / "annotations"
    / "annotation_train.odgt"
)

with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
    first_record = json.loads(file.readline())

print("IMAGE ID:")
print(first_record["ID"])

print("\nNUMBER OF ANNOTATED PEOPLE:")
print(len(first_record["gtboxes"]))

print("\nFIRST PERSON ANNOTATION:")
pprint.pprint(first_record["gtboxes"][0])

print("\nANNOTATION INSPECTION COMPLETED")