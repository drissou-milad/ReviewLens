
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

# 1. Load data and model
print("Loading data and model...")

df = pd.read_csv("dataset/raw/train.csv")
model = joblib.load("models/reviewlens_baseline.joblib")

X = df["text"]
y = df["label"]

# 2. Reproduce the original split
_, X_val, _, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Predict validation data
print("Analyzing prediction errors...")

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)

results = pd.DataFrame({
    "text": X_val.values,
    "actual": y_val.values,
    "predicted": predictions,
    "confidence": probabilities.max(axis=1)
})

errors = results[
    results["actual"] != results["predicted"]
].copy()

errors["error_type"] = errors.apply(
    lambda row: (
        "Negative predicted as Positive"
        if row["actual"] == 0
        else "Positive predicted as Negative"
    ),
    axis=1
)

print("\nTotal errors:", len(errors))

# 4. Show representative errors
for error_type in errors["error_type"].unique():

    print("\n" + "=" * 60)
    print(error_type)
    print("=" * 60)

    subset = errors[errors["error_type"] == error_type]

    for _, row in subset.head(10).iterrows():
        print("\nActual:", row["actual"])
        print("Predicted:", row["predicted"])
        print("Confidence:", round(row["confidence"], 4))
        print("Review:", row["text"][:500])

# 5. Save errors
os.makedirs("reports", exist_ok=True)

errors.to_csv(
    "reports/error_analysis.csv",
    index=False
)

print("\nError analysis saved to reports/error_analysis.csv")

# 6. Inspect influential features
vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

features = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

feature_importance = pd.DataFrame({
    "word": features,
    "coefficient": coefficients
})

print("\nTOP 20 NEGATIVE FEATURES")

print(
    feature_importance.nsmallest(20, "coefficient")
    .to_string(index=False)
)

print("\nTOP 20 POSITIVE FEATURES")

print(
    feature_importance.nlargest(20, "coefficient")
    .sort_values("coefficient", ascending=False)
    .to_string(index=False)
)

print("\nError analysis completed!")
