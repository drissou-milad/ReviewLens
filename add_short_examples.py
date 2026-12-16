
import csv
from pathlib import Path

OUTPUT = Path("dataset/robustness/robustness_benchmark_v2.csv")

examples = [
    {
        "id": "SHO001",
        "text": "Absolutely delicious!",
        "category": "short",
        "expected_label": "1",
        "reason": "Clear positive evaluation."
    },
    {
        "id": "SHO002",
        "text": "Never coming back.",
        "category": "short",
        "expected_label": "0",
        "reason": "Explicit intention not to return."
    },
    {
        "id": "SHO003",
        "text": "Loved every minute!",
        "category": "short",
        "expected_label": "1",
        "reason": "Strong positive expression."
    },
    {
        "id": "SHO004",
        "text": "Complete disaster.",
        "category": "short",
        "expected_label": "0",
        "reason": "Explicit negative evaluation."
    },
    {
        "id": "SHO005",
        "text": "Pretty good!",
        "category": "short",
        "expected_label": "1",
        "reason": "Direct positive evaluation."
    },
    {
        "id": "SHO006",
        "text": "Waste of money.",
        "category": "short",
        "expected_label": "0",
        "reason": "Explicit negative value judgment."
    },
    {
        "id": "SHO007",
        "text": "Simply perfect.",
        "category": "short",
        "expected_label": "1",
        "reason": "Strong positive evaluation."
    },
    {
        "id": "SHO008",
        "text": "Cold and tasteless.",
        "category": "short",
        "expected_label": "0",
        "reason": "Negative evaluation of food quality."
    },
    {
        "id": "SHO009",
        "text": "Not impressed.",
        "category": "short",
        "expected_label": "0",
        "reason": "Explicit lack of positive satisfaction."
    },
    {
        "id": "SHO010",
        "text": "Worth every penny!",
        "category": "short",
        "expected_label": "1",
        "reason": "Clear positive value judgment."
    }
]

fields = ["id", "text", "category", "expected_label", "reason"]

with OUTPUT.open("a", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writerows(examples)

print(f"Added {len(examples)} short examples.")
