
import csv
from pathlib import Path

OUTPUT = Path("dataset/robustness/robustness_benchmark_v2.csv")

examples = [
    {
        "id": "COM001",
        "text": "I expected much worse, but the experience turned out to be surprisingly pleasant.",
        "category": "complex",
        "expected_label": "1",
        "reason": "The final evaluation is explicitly positive despite low initial expectations."
    },
    {
        "id": "COM002",
        "text": "Hardly the best restaurant in town.",
        "category": "complex",
        "expected_label": "0",
        "reason": "Indirect expression communicates a negative comparison."
    },
    {
        "id": "COM003",
        "text": "I wouldn't call the food particularly impressive.",
        "category": "complex",
        "expected_label": "0",
        "reason": "Understated negative evaluation of food quality."
    },
    {
        "id": "COM004",
        "text": "Despite a few minor problems, I genuinely enjoyed my visit.",
        "category": "complex",
        "expected_label": "1",
        "reason": "Explicit overall positive evaluation outweighs minor problems."
    },
    {
        "id": "COM005",
        "text": "It could have been worse, but I certainly wouldn't recommend it.",
        "category": "complex",
        "expected_label": "0",
        "reason": "Explicit negative recommendation determines the overall sentiment."
    },
    {
        "id": "COM006",
        "text": "The service left a lot to be desired.",
        "category": "complex",
        "expected_label": "0",
        "reason": "Idiomatic expression communicates dissatisfaction."
    },
    {
        "id": "COM007",
        "text": "I was pleasantly surprised by how good everything was.",
        "category": "complex",
        "expected_label": "1",
        "reason": "Clear positive evaluation expressed through an expectation contrast."
    },
    {
        "id": "COM008",
        "text": "For the price, I expected something considerably better.",
        "category": "complex",
        "expected_label": "0",
        "reason": "Negative evaluation implied by unmet expectations."
    },
    {
        "id": "COM009",
        "text": "The food was not exactly what I would describe as fresh.",
        "category": "complex",
        "expected_label": "0",
        "reason": "Indirect negative description of food freshness."
    },
    {
        "id": "COM010",
        "text": "I have no complaints whatsoever about my experience.",
        "category": "complex",
        "expected_label": "1",
        "reason": "Explicit absence of complaints indicates a positive evaluation."
    }
]

fields = ["id", "text", "category", "expected_label", "reason"]

with OUTPUT.open("a", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writerows(examples)

print(f"Added {len(examples)} complex-expression examples.")
