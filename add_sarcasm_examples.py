
import csv
from pathlib import Path

OUTPUT = Path("dataset/robustness/robustness_benchmark_v2.csv")

examples = [
    {
        "id": "SAR001",
        "text": "Wonderful service! I only waited two hours for my food.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Positive wording contrasts with an excessively long wait."
    },
    {
        "id": "SAR002",
        "text": "Fantastic restaurant! The food was completely inedible.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Positive opening is contradicted by an explicit negative evaluation."
    },
    {
        "id": "SAR003",
        "text": "What a lovely experience, being ignored by the staff all evening.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Positive wording is used ironically to describe poor service."
    },
    {
        "id": "SAR004",
        "text": "Five stars for making me regret coming here.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Mock praise communicates dissatisfaction."
    },
    {
        "id": "SAR005",
        "text": "Great job! My order was wrong for the third time.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Apparent praise contradicts repeated order errors."
    },
    {
        "id": "SAR006",
        "text": "Amazing! Exactly what I wanted: a broken product.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Positive expression is contradicted by product failure."
    },
    {
        "id": "SAR007",
        "text": "I just love paying extra for food that arrives cold.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Apparent enthusiasm communicates frustration about price and quality."
    },
    {
        "id": "SAR008",
        "text": "Best experience ever. I will make sure never to return.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Positive superlative conflicts with explicit refusal to return."
    },
    {
        "id": "SAR009",
        "text": "Oh, perfect. Another delay and no explanation.",
        "category": "sarcasm",
        "expected_label": "0",
        "reason": "Positive expression is used ironically to describe a service failure."
    },
    {
        "id": "SAR010",
        "text": "Brilliant experience, everything worked exactly as expected.",
        "category": "sarcasm",
        "expected_label": "",
        "reason": "This is a positive literal contrast case, not clear sarcasm."
    }
]

fields = ["id", "text", "category", "expected_label", "reason"]

with OUTPUT.open("a", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writerows(examples)

print(f"Added {len(examples)} sarcasm examples.")
