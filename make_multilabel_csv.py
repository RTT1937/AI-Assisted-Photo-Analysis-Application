import os
import csv
from collections import defaultdict

# Path to dataset folder containing category subfolders
DATASET_DIR = "dataset"
OUTPUT_CSV = "labels_multilabel.csv"

# Read category folder names
categories = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d))
])

print("\nDetected Categories:")
for c in categories:
    print(f"  - {c}")

# Build mapping of filename → set(categories)
labels_map = defaultdict(set)

for category in categories:
    folder_path = os.path.join(DATASET_DIR, category)
    files = os.listdir(folder_path)

    print(f"Scanning folder: {category} ({len(files)} images)")

    for fname in files:
        # Add category to this image’s label set
        labels_map[fname].add(category)

# Write CSV file
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    header = ["filename"] + categories
    writer.writerow(header)

    for fname, cats in labels_map.items():
        row = [fname] + [1 if c in cats else 0 for c in categories]
        writer.writerow(row)

print(f"\nCSV generated successfully: {OUTPUT_CSV}")
print(f"Total unique images indexed: {len(labels_map)}")