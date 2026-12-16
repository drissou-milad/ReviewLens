
import csv
from pathlib import Path

OUTPUT = Path("dataset/robustness/robustness_benchmark_v2.csv")

examples = [
    {
        "id": "AMB001",
        "text": "It was okay, nothing special.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Mild and neutral evaluation without a clear polarity."
    },
    {
        "id": "AMB002",
        "text": "The experience was average.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Neutral assessment with no explicit positive or negative sentiment."
    },
    {
        "id": "AMB003",
        "text": "Some things were good, others were disappointing.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Conflicting evaluations with no clear overall sentiment."
    },
    {
        "id": "AMB004",
        "text": "I have mixed feelings about this place.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "The author explicitly reports mixed feelings."
    },
    {
        "id": "AMB005",
        "text": "It was neither great nor terrible.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Explicitly balanced evaluation."
    },
    {
        "id": "AMB006",
        "text": "The food was acceptable.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Acceptable indicates adequacy but not necessarily positive satisfaction."
    },
    {
        "id": "AMB007",
        "text": "There were good and bad aspects.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Both polarities are present without an overall judgment."
    },
    {
        "id": "AMB008",
        "text": "It was fine, I guess.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Hesitant and weak evaluation with unclear polarity."
    },
    {
        "id": "AMB009",
        "text": "Nothing particularly stood out.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Lack of a clear evaluation."
    },
    {
        "id": "AMB010",
        "text": "The place met my expectations.",
        "category": "ambiguous",
        "expected_label": "",
        "reason": "Expectation fulfillment does not necessarily imply positive or negative sentiment."
    }
]

fields = ["id", "text", "category", "expected_label", "reason"]

with OUTPUT.open("a", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writerows(examples)

print(f"Added {len(examples)} ambiguous examples.")
