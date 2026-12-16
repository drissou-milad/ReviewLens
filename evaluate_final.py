
import os
import json
import time
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("=" * 55)
print("REVIEWLENS - FINAL MODEL EVALUATION")
print("=" * 55)

# 1. Load the complete training dataset
print("\nLoading training data...")

train_df = pd.read_csv("dataset/raw/train.csv")

X_train = train_df["text"]
y_train = train_df["label"]

print("Training samples:", len(X_train))

# 2. Load the untouched official test dataset
print("\nLoading official test data...")

test_df = pd.read_csv("dataset/raw/test.csv")

X_test = test_df["text"]
y_test = test_df["label"]

print("Test samples:", len(X_test))

# 3. Build the final pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=100000,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b"
        )
    ),
    (
        "classifier",
        LinearSVC(
            C=1.0,
            max_iter=2000
        )
    )
])

# 4. Train on all training data
print("\nTraining final Linear SVM...")

start = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start

print("Training completed in", round(training_time, 2), "seconds")

# 5. Evaluate once on official test data
print("\nEvaluating on official test set...")

y_pred = model.predict(X_test)

results = {
    "model": "TF-IDF + Linear SVM",
    "training_samples": len(X_train),
    "test_samples": len(X_test),
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1_score": f1_score(y_test, y_pred),
    "training_time_seconds": round(training_time, 2)
}

print("\n===== FINAL TEST RESULTS =====")

for key, value in results.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

# 6. Classification report
print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"],
    output_dict=True
)

print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"]
))

# 7. Confusion matrix
matrix = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(matrix)

# 8. Save artifacts
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(model, "models/reviewlens_final.joblib")

with open("reports/final_test_metrics.json", "w") as file:
    json.dump(results, file, indent=4)

with open("reports/final_classification_report.json", "w") as file:
    json.dump(report, file, indent=4)

pd.DataFrame(
    matrix,
    index=["Actual Negative", "Actual Positive"],
    columns=["Predicted Negative", "Predicted Positive"]
).to_csv("reports/final_confusion_matrix.csv")

print("\nFinal model saved successfully!")
print("Final metrics saved successfully!")
print("Confusion matrix saved successfully!")
print("\nFINAL EVALUATION COMPLETED!")
