
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "reviewlens_calibrated.joblib"
PREDICTIONS_PATH = ROOT / "reports" / "robustness_v2_predictions.csv"
OUTPUT_PATH = ROOT / "reports" / "robustness_error_explanations.csv"


def main():
    print("Loading calibrated model...")
    artifact = joblib.load(MODEL_PATH)

    vectorizer = artifact["vectorizer"]
    calibrated_model = artifact["classifier"]

    # CalibratedClassifierCV wraps the original LinearSVC.
    svm = calibrated_model.calibrated_classifiers_[0].estimator

    if not hasattr(svm, "coef_"):
        raise TypeError("The underlying classifier has no coef_ attribute.")

    feature_names = vectorizer.get_feature_names_out()
    coefficients = svm.coef_[0]

    print("Loading robustness predictions...")
    df = pd.read_csv(PREDICTIONS_PATH)

    errors = df[
        df["expected_label"].notna()
        & (df["expected_label"] != df["predicted_label"])
    ].copy()

    print(f"Number of errors: {len(errors)}")

    results = []

    for _, row in errors.iterrows():
        text = str(row["text"])
        vector = vectorizer.transform([text])

        contributions = vector.multiply(coefficients).toarray()[0]

        positive_indices = contributions.argsort()[-10:][::-1]
        negative_indices = contributions.argsort()[:10]

        positive_terms = [
            f"{feature_names[i]} ({contributions[i]:+.4f})"
            for i in positive_indices
            if contributions[i] > 0
        ]

        negative_terms = [
            f"{feature_names[i]} ({contributions[i]:+.4f})"
            for i in negative_indices
            if contributions[i] < 0
        ]

        results.append({
            "id": row["id"],
            "category": row["category"],
            "text": text,
            "expected_label": int(row["expected_label"]),
            "predicted_label": int(row["predicted_label"]),
            "positive_probability": row["positive_probability"],
            "positive_contributing_terms": " | ".join(positive_terms),
            "negative_contributing_terms": " | ".join(negative_terms),
        })

    output = pd.DataFrame(results)
    output.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\nEXPLANATION RESULTS")
    print(f"Analyzed errors: {len(output)}")
    print(f"Saved to: {OUTPUT_PATH}")

    for _, row in output.iterrows():
        print(f"\n{row['id']} - {row['category']}")
        print(f"Review: {row['text']}")
        print("Positive contributions:")
        print(row["positive_contributing_terms"])
        print("Negative contributions:")
        print(row["negative_contributing_terms"])


if __name__ == "__main__":
    main()
