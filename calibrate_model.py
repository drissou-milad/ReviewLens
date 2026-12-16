
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "raw" / "train.csv"
REFERENCE_MODEL_PATH = BASE_DIR / "models" / "reviewlens_final.joblib"

OUTPUT_MODEL_PATH = BASE_DIR / "models" / "reviewlens_calibrated.joblib"
OUTPUT_METRICS_PATH = BASE_DIR / "reports" / "calibration_metrics.json"

RANDOM_STATE = 42

def main():
    start_time = time.time()

    print("Loading training dataset...")
    df = pd.read_csv(DATA_PATH)

    X = df["text"].astype(str)
    y = df["label"].astype(int)

    print(f"Total samples: {len(df):,}")

    # 80% training, 20% temporary holdout
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Split temporary holdout into 10% calibration and 10% evaluation
    X_cal, X_eval, y_cal, y_eval = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print(f"Training samples: {len(X_train):,}")
    print(f"Calibration samples: {len(X_cal):,}")
    print(f"Evaluation samples: {len(X_eval):,}")

    print("\nLoading reference model configuration...")
    reference_model = joblib.load(REFERENCE_MODEL_PATH)

    reference_vectorizer = reference_model.named_steps["tfidf"]
    reference_classifier = reference_model.named_steps["classifier"]

    print("\nCreating a fresh TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        **reference_vectorizer.get_params()
    )

    print("Fitting TF-IDF on training data only...")
    X_train_vectors = vectorizer.fit_transform(X_train)

    print(f"Number of features: {X_train_vectors.shape[1]:,}")

    print("\nTraining Linear SVM...")
    classifier = LinearSVC(
        **reference_classifier.get_params()
    )
    classifier.fit(X_train_vectors, y_train)

    print("\nTransforming calibration and evaluation data...")
    X_cal_vectors = vectorizer.transform(X_cal)
    X_eval_vectors = vectorizer.transform(X_eval)

    print("\nFitting sigmoid calibration...")
    calibrated_model = CalibratedClassifierCV(
        FrozenEstimator(classifier),
        method="sigmoid",
    )
    calibrated_model.fit(X_cal_vectors, y_cal)

    print("\nEvaluating on independent evaluation data...")
    probabilities = calibrated_model.predict_proba(X_eval_vectors)[:, 1]
    predictions = calibrated_model.predict(X_eval_vectors)

    metrics = {
        "model": "TF-IDF + Linear SVM + Sigmoid Calibration",
        "training_samples": int(len(X_train)),
        "calibration_samples": int(len(X_cal)),
        "evaluation_samples": int(len(X_eval)),
        "accuracy": float(accuracy_score(y_eval, predictions)),
        "f1_score": float(f1_score(y_eval, predictions)),
        "brier_score": float(brier_score_loss(y_eval, probabilities)),
        "log_loss": float(log_loss(y_eval, probabilities)),
        "mean_predicted_probability": float(np.mean(probabilities)),
        "training_time_seconds": round(time.time() - start_time, 2),
        "calibration_method": "sigmoid",
        "random_state": RANDOM_STATE,
    }

    print("\nSaving calibrated model...")
    OUTPUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": calibrated_model,
        },
        OUTPUT_MODEL_PATH,
    )

    with open(OUTPUT_METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nCALIBRATION EVALUATION METRICS")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nCalibration experiment completed.")

if __name__ == "__main__":
    main()