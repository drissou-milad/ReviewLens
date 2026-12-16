
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "reviewlens_calibrated.joblib"
DATASET_PATH = (
    BASE_DIR / "dataset" / "robustness" / "robustness_benchmark_v2.csv"
)

OUTPUT_PATH = BASE_DIR / "reports" / "robustness_v2_predictions.csv"
METRICS_PATH = BASE_DIR / "reports" / "robustness_v2_metrics.json"

REQUIRED_COLUMNS = [
    "id",
    "text",
    "category",
    "expected_label",
    "reason",
]


def load_benchmark():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Benchmark not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Benchmark is empty.")

    if df["id"].duplicated().any():
        raise ValueError("Duplicate benchmark IDs detected.")

    if df["text"].isna().any() or (df["text"].str.strip() == "").any():
        raise ValueError("Empty review text detected.")

    valid_labels = df["expected_label"].dropna().isin([0, 1])

    if not valid_labels.all():
        raise ValueError("Labels must be 0, 1, or empty.")

    if df["reason"].isna().any() or (
        df["reason"].astype(str).str.strip() == ""
    ).any():
        raise ValueError("Missing annotation reasons detected.")

    return df


def calculate_metrics(expected, predicted):
    return {
        "accuracy": round(
            float(accuracy_score(expected, predicted)), 4
        ),
        "precision": round(
            float(precision_score(
                expected, predicted, zero_division=0
            )), 4
        ),
        "recall": round(
            float(recall_score(
                expected, predicted, zero_division=0
            )), 4
        ),
        "f1_score": round(
            float(f1_score(
                expected, predicted, zero_division=0
            )), 4
        ),
    }


def main():
    print("Loading benchmark V2...")
    df = load_benchmark()

    print(f"Total benchmark cases: {len(df)}")

    print("\nLoading calibrated model...")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)
    vectorizer = artifact["vectorizer"]
    classifier = artifact["classifier"]

    print("Generating predictions...")
    vectors = vectorizer.transform(df["text"])

    probabilities = classifier.predict_proba(vectors)
    predictions = classifier.predict(vectors)

    df["predicted_label"] = predictions.astype(int)
    df["predicted_sentiment"] = df["predicted_label"].map(
        {0: "Negative", 1: "Positive"}
    )
    df["positive_probability"] = probabilities[:, 1]
    df["confidence"] = probabilities.max(axis=1)

    df["confidence_level"] = pd.cut(
        df["confidence"],
        bins=[0.0, 0.60, 0.80, 1.0],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    ).astype(str)

    # Evaluate only examples with reliable binary annotations.
    labeled = df[df["expected_label"].notna()].copy()
    labeled["expected_label"] = labeled["expected_label"].astype(int)

    labeled["correct"] = (
        labeled["expected_label"] == labeled["predicted_label"]
    )

    overall_metrics = calculate_metrics(
        labeled["expected_label"],
        labeled["predicted_label"],
    )

    # Category-level evaluation.
    category_results = []

    for category, group in df.groupby("category", sort=True):
        known = group[group["expected_label"].notna()].copy()

        result = {
            "category": category,
            "total_cases": int(len(group)),
            "labeled_cases": int(len(known)),
            "ambiguous_cases": int(group["expected_label"].isna().sum()),
            "mean_confidence": round(
                float(group["confidence"].mean()), 4
            ),
        }

        if not known.empty:
            known["expected_label"] = known["expected_label"].astype(int)

            result.update(
                calculate_metrics(
                    known["expected_label"],
                    known["predicted_label"],
                )
            )
        else:
            result.update({
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
            })

        category_results.append(result)

    # Ambiguous examples are analyzed separately.
    ambiguous = df[df["expected_label"].isna()].copy()

    ambiguous_summary = {
        "count": int(len(ambiguous)),
        "predicted_negative": int(
            (ambiguous["predicted_label"] == 0).sum()
        ),
        "predicted_positive": int(
            (ambiguous["predicted_label"] == 1).sum()
        ),
        "mean_confidence": (
            round(float(ambiguous["confidence"].mean()), 4)
            if not ambiguous.empty else None
        ),
    }

    metrics = {
        "benchmark": "ReviewLens Robustness Benchmark V2",
        "model": "TF-IDF + Linear SVM + Sigmoid Calibration",
        "total_cases": int(len(df)),
        "labeled_cases": int(len(labeled)),
        "ambiguous_cases": int(len(ambiguous)),
        "overall_metrics": overall_metrics,
        "category_results": category_results,
        "ambiguous_analysis": ambiguous_summary,
        "limitations": [
            "Small manually curated diagnostic benchmark.",
            "Not a statistically representative sample of real-world reviews.",
            "Ambiguous examples are excluded from standard classification metrics.",
            "Results are exploratory and must not be interpreted as general performance.",
            "The benchmark must not be used for model training or tuning.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print("\nROBUSTNESS V2 RESULTS")
    print(f"Total cases: {len(df)}")
    print(f"Labeled cases: {len(labeled)}")
    print(f"Ambiguous cases: {len(ambiguous)}")

    print("\nOVERALL METRICS")
    for name, value in overall_metrics.items():
        print(f"{name}: {value}")

    print("\nRESULTS BY CATEGORY")
    for result in category_results:
        print(
            f"{result['category']}: "
            f"labeled={result['labeled_cases']}, "
            f"accuracy={result.get('accuracy')}, "
            f"F1={result.get('f1_score')}, "
            f"confidence={result['mean_confidence']}"
        )

    print("\nAMBIGUOUS EXAMPLES ANALYSIS")
    for name, value in ambiguous_summary.items():
        print(f"{name}: {value}")

    print("\nFiles saved:")
    print(OUTPUT_PATH)
    print(METRICS_PATH)


if __name__ == "__main__":
    main()
