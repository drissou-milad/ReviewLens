
import csv
from collections import Counter
from pathlib import Path

PATH = Path("dataset/robustness/robustness_benchmark_v2.csv")

ALLOWED_CATEGORIES = {
    "negation", "short", "mixed",
    "sarcasm", "complex", "ambiguous"
}
ALLOWED_LABELS = {"0", "1", ""}

with PATH.open("r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    rows = list(reader)
    columns = reader.fieldnames

errors = []
warnings = []

expected_columns = [
    "id", "text", "category", "expected_label", "reason"
]

if columns != expected_columns:
    errors.append(f"Unexpected columns: {columns}")

ids = [row["id"] for row in rows]
texts = [row["text"] for row in rows]

if len(rows) != 60:
    errors.append(f"Expected 60 rows, found {len(rows)}")

if len(ids) != len(set(ids)):
    errors.append("Duplicate IDs detected.")

if len(texts) != len(set(texts)):
    errors.append("Duplicate review texts detected.")

for index, row in enumerate(rows, start=2):
    for field, value in row.items():
        if "\ufeff" in (value or ""):
            warnings.append(
                f"Hidden BOM character in row {index}, field '{field}'"
            )

    if not row["id"]:
        errors.append(f"Missing ID at row {index}")

    if not row["text"].strip():
        errors.append(f"Empty text at row {index}")

    if row["category"] not in ALLOWED_CATEGORIES:
        errors.append(
            f"Invalid category at row {index}: {row['category']}"
        )

    if row["expected_label"] not in ALLOWED_LABELS:
        errors.append(
            f"Invalid label at row {index}: {row['expected_label']}"
        )

    if not row["reason"].strip():
        errors.append(f"Missing annotation reason at row {index}")

counts = Counter(row["category"] for row in rows)

print("\n--- ROBUSTNESS BENCHMARK V2 AUDIT ---")
print(f"Total rows: {len(rows)}")
print(f"Unique IDs: {len(set(ids))}")
print(f"Unique texts: {len(set(texts))}")

print("\nCategory distribution:")
for category, count in sorted(counts.items()):
    print(f"  {category}: {count}")

print("\nLabel distribution:")
print(f"  Negative (0): {sum(r['expected_label'] == '0' for r in rows)}")
print(f"  Positive (1): {sum(r['expected_label'] == '1' for r in rows)}")
print(f"  Unlabeled: {sum(r['expected_label'] == '' for r in rows)}")

print("\nErrors:")
if errors:
    for error in errors:
        print(f"  ERROR: {error}")
else:
    print("  None")

print("\nWarnings:")
if warnings:
    for warning in warnings:
        print(f"  WARNING: {warning}")
else:
    print("  None")

print("\nAudit status:", "CHECK REQUIRED" if errors or warnings else "PASS")
