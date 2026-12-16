
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "raw" / "train.csv"
MODEL_PATH = BASE_DIR / "models" / "reviewlens_calibrated.joblib"

CURVE_PATH = BASE_DIR / "reports" / "calibration_curve.csv"
FIGURE_PATH = BASE_DIR / "reports" / "figures" / "calibration_curve.png"
METRICS_PATH = BASE_DIR / "reports" / "calibration_evaluation.json"

RANDOM_STATE = 42
N_BINS = 10


def calculate_ece(y_true, probabilities, n_bins=10):
    """Calculate Expected Calibration Error using equal-width bins."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    rows = []

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)

        count = int(mask.sum())

        if count == 0:
            continue

        mean_probability = float(probabilities[mask].mean())
        observed_frequency = float(y_true[mask].mean())

        ece += (count / len(y_true)) * abs(
            mean_probability - observed_frequency
        )

        rows.append({
            "bin": i + 1,
            "lower_bound": lower,
            "upper_bound": upper,
            "sample_count": count,
            "mean_predicted_probability": mean_probability,
            "observed_positive_frequency": observed_frequency,
        })

    return float(ece), rows


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    X = df["text"].astype(str)
    y = df["label"].astype(int)

    _, X_temp, _, y_temp = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    _, X_eval, _, y_eval = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print(f"Evaluation samples: {len(X_eval):,}")

    print("\nLoading calibrated model...")
    artifact = joblib.load(MODEL_PATH)

    vectorizer = artifact["vectorizer"]
    classifier = artifact["classifier"]

    print("Transforming evaluation data...")
    X_eval_vectors = vectorizer.transform(X_eval)

    print("Calculating probabilities...")
    probabilities = classifier.predict_proba(X_eval_vectors)[:, 1]

    y_true = y_eval.to_numpy()

    print("Calculating calibration metrics...")
    ece, rows = calculate_ece(y_true, probabilities, N_BINS)

    metrics = {
        "model": "TF-IDF + Linear SVM + Sigmoid Calibration",
        "evaluation_samples": len(y_true),
        "number_of_bins": N_BINS,
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities)),
        "expected_calibration_error": ece,
        "mean_predicted_probability": float(probabilities.mean()),
        "observed_positive_frequency": float(y_true.mean()),
    }

    print("\nSaving calibration curve data...")
    CURVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(CURVE_PATH, index=False)

    print("Generating calibration plot...")
    curve = pd.DataFrame(rows)

    plt.figure(figsize=(8, 8))
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )
    plt.plot(
        curve["mean_predicted_probability"],
        curve["observed_positive_frequency"],
        marker="o",
        label="ReviewLens",
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive frequency")
    plt.title("ReviewLens - Calibration Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_PATH, dpi=300)
    plt.close()

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nCALIBRATION QUALITY RESULTS")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nFiles saved:")
    print(CURVE_PATH)
    print(FIGURE_PATH)
    print(METRICS_PATH)


if __name__ == "__main__":
    main()
