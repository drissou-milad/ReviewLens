
import csv
from pathlib import Path

OUTPUT = Path("dataset/robustness/robustness_benchmark_v2.csv")

examples = [
    {
        "id": "MIX001",
        "text": "The food was excellent, but the service was terrible.",
        "category": "mixed",
        "expected_label": "0",
        "reason": "Strong negative service experience outweighs positive food evaluation."
    },
    {
        "id": "MIX002",
        "text": "The staff were friendly and the atmosphere was lovely, but the food was disappointing.",
        "category": "mixed",
        "expected_label": "",
        "reason": "Positive service and atmosphere conflict with negative food evaluation; overall sentiment is unclear."
    },
    {
        "id": "MIX003",
        "text": "I loved the food, although the prices were a little high.",
        "category": "mixed",
        "expected_label": "1",
        "reason": "Positive food evaluation outweighs a mild price complaint."
    },
    {
        "id": "MIX004",
        "text": "Great location, awful customer service.",
        "category": "mixed",
        "expected_label": "",
        "reason": "Positive location and negative service with no clear overall preference."
    },
    {
        "id": "MIX005",
        "text": "The room was clean and comfortable, but the noise made sleeping impossible.",
        "category": "mixed",
        "expected_label": "0",
        "reason": "Severe negative impact on the main purpose of the stay."
    },
    {
        "id": "MIX006",
        "text": "The meal was delicious and the portions were generous, despite the slow service.",
        "category": "mixed",
        "expected_label": "1",
        "reason": "Strong positive food evaluation with a limited service complaint."
    },
    {
        "id": "MIX007",
        "text": "Beautiful interior, disappointing food, and extremely high prices.",
        "category": "mixed",
        "expected_label": "0",
        "reason": "Multiple substantial negative evaluations outweigh the positive decor."
    },
    {
        "id": "MIX008",
        "text": "The product works perfectly, but delivery took much longer than expected.",
        "category": "mixed",
        "expected_label": "",
        "reason": "Positive product quality and negative delivery experience; overall sentiment depends on customer priorities."
    },
    {
        "id": "MIX009",
        "text": "Friendly staff, quick service, and delicious food. I will definitely return.",
        "category": "mixed",
        "expected_label": "1",
        "reason": "Consistently positive evaluation; included as a contrast case."
    },
    {
        "id": "MIX010",
        "text": "The food was cold, the staff were rude, and the prices were unreasonable, although the decor was nice.",
        "category": "mixed",
        "expected_label": "0",
        "reason": "Several strong negative evaluations outweigh one positive detail."
    }
]

fields = ["id", "text", "category", "expected_label", "reason"]

with OUTPUT.open("a", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writerows(examples)

print(f"Added {len(examples)} mixed-sentiment examples.")
