
import os
import json
import time
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("Loading dataset...")

df = pd.read_csv("dataset/raw/train.csv")

X = df["text"]
y = df["label"]

# Reproduce exactly the original split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training:", len(X_train))
print("Validation:", len(X_val))

# Use the same TF-IDF configuration as the baseline
print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    max_features=100000,
    sublinear_tf=True,
    token_pattern=r"(?u)\b\w+\b"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("TF-IDF features:", X_train_tfidf.shape[1])

# Load the previously measured baseline
with open("reports/baseline_metrics.json", "r") as file:
    baseline = json.load(file)

results = [{
    "model": "Logistic Regression",
    "accuracy": baseline["accuracy"],
    "precision": baseline["precision"],
    "recall": baseline["recall"],
    "f1_score": baseline["f1_score"],
    "training_time_seconds": None
}]

# Compare additional classifiers
models = {
    "Linear SVM": LinearSVC(C=1.0, max_iter=2000),
    "Multinomial Naive Bayes": MultinomialNB(alpha=1.0)
}

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    start = time.perf_counter()

    classifier.fit(X_train_tfidf, y_train)

    training_time = time.perf_counter() - start

    predictions = classifier.predict(X_val_tfidf)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions),
        "recall": recall_score(y_val, predictions),
        "f1_score": f1_score(y_val, predictions),
        "training_time_seconds": round(training_time, 2)
    }

    results.append(metrics)

    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall:", round(metrics["recall"], 4))
    print("F1-score:", round(metrics["f1_score"], 4))
    print("Training time:", round(training_time, 2), "seconds")

# Final comparison
comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="f1_score",
    ascending=False
)

os.makedirs("reports", exist_ok=True)

comparison.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\n===== MODEL COMPARISON =====")
print(comparison.to_string(index=False))

print("\nComparison saved to reports/model_comparison.csv")
print("\nModel comparison completed!")
