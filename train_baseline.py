
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Loading training dataset...")

df = pd.read_csv("dataset/raw/train.csv")

X = df["text"]
y = df["label"]

print("Splitting dataset...")

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nBuilding model...")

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
        LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs"
        )
    )
])

print("\nTraining baseline model...")
model.fit(X_train, y_train)

print("\nEvaluating model...")

y_pred = model.predict(X_val)

results = {
    "accuracy": accuracy_score(y_val, y_pred),
    "precision": precision_score(y_val, y_pred),
    "recall": recall_score(y_val, y_pred),
    "f1_score": f1_score(y_val, y_pred)
}

print("\n===== VALIDATION RESULTS =====")

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_val,
    y_pred,
    target_names=["Negative", "Positive"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(model, "models/reviewlens_baseline.joblib")

with open("reports/baseline_metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nModel saved successfully!")
print("Metrics saved successfully!")
print("\nBaseline training completed!")
