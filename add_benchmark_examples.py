
import csv
from pathlib import Path

OUTPUT = Path("dataset/robustness/robustness_benchmark_v2.csv")

examples = [
    {
        "id": "NEG001",
        "text": "The food was not good.",
        "category": "negation",
        "expected_label": 0,
        "reason": "Direct negation of a positive evaluation."
    },
    {
        "id": "NEG002",
        "text": "I would not recommend this restaurant.",
        "category": "negation",
        "expected_label": 0,
        "reason": "Explicit negative recommendation."
    },
    {
        "id": "NEG003",
        "text": "The service was not bad at all.",
        "category": "negation",
        "expected_label": 1,
        "reason": "Negation reverses a negative evaluation."
    },
    {
        "id": "NEG004",
        "text": "I didn't hate the experience.",
        "category": "negation",
        "expected_label": "",
        "reason": "Weak positive implication; sentiment is not sufficiently explicit."
    },
    {
        "id": "NEG005",
        "text": "This is not the worst place I've visited.",
        "category": "negation",
        "expected_label": "",
        "reason": "Comparative negation does not establish clearly positive sentiment."
    },
    {
        "id": "NEG006",
        "text": "The staff were not friendly.",
        "category": "negation",
        "expected_label": 0,
        "reason": "Negation of a positive description of staff."
    },
    {
        "id": "NEG007",
        "text": "I cannot say that the food was disappointing.",
        "category": "negation",
        "expected_label": "",
        "reason": "Indirect negation leaves the overall sentiment unclear."
    },
    {
        "id": "NEG008",
        "text": "The room was never clean.",
        "category": "negation",
        "expected_label": 0,
        "reason": "Negative evaluation expressed through never."
    },
    {
        "id": "NEG009",
        "text": "The experience was anything but enjoyable.",
        "category": "negation",
        "expected_label": 0,
        "reason": "Expression explicitly rejects a positive evaluation."
    },
    {
        "id": "NEG010",
        "text": "I wouldn't say the service was terrible.",
        "category": "negation",
        "expected_label": "",
        "reason": "Rejecting a negative evaluation does not necessarily imply a positive one."
    }
]

with OUTPUT.open("a", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["id", "text", "category", "expected_label", "reason"]
    )
    writer.writerows(examples)

print(f"Added {len(examples)} examples to {OUTPUT}")
