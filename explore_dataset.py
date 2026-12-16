
import os
import pandas as pd
import matplotlib.pyplot as plt

# Load training data only
df = pd.read_csv("dataset/raw/train.csv")

# Output directory
os.makedirs("reports/figures", exist_ok=True)

print("=" * 55)
print("REVIEWLENS - EXPLORATORY DATA ANALYSIS")
print("=" * 55)

# 1. Review examples
print("\n--- NEGATIVE REVIEW EXAMPLES ---")
for review in df[df["label"] == 0]["text"].head(3):
    print("-", review[:500], "\n")

print("\n--- POSITIVE REVIEW EXAMPLES ---")
for review in df[df["label"] == 1]["text"].head(3):
    print("-", review[:500], "\n")

# 2. Add text length
df["text_length"] = df["text"].str.len()

print("\n--- TEXT LENGTH BY SENTIMENT ---")
print(
    df.groupby("label")["text_length"]
    .agg(["count", "mean", "median", "min", "max"])
)

# 3. Very short reviews
print("\n--- VERY SHORT REVIEWS (10 CHARACTERS OR LESS) ---")
short_reviews = df[df["text_length"] <= 10]

print("Count:", len(short_reviews))
print(short_reviews[["text", "label"]].head(10).to_string(index=False))

# 4. Length distribution
plt.figure(figsize=(10, 6))

for label, name in [(0, "Negative"), (1, "Positive")]:
    values = df[df["label"] == label]["text_length"]
    plt.hist(
        values,
        bins=50,
        range=(0, 3000),
        alpha=0.5,
        label=name
    )

plt.title("Review Length Distribution by Sentiment")
plt.xlabel("Number of Characters")
plt.ylabel("Number of Reviews")
plt.legend()
plt.tight_layout()

plt.savefig("reports/figures/review_length_distribution.png")
plt.close()

# 5. Sentiment distribution
counts = df["label"].value_counts().sort_index()

plt.figure(figsize=(7, 5))
counts.plot(kind="bar")
plt.title("Sentiment Class Distribution")
plt.xlabel("Sentiment Label (0 = Negative, 1 = Positive)")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/figures/sentiment_distribution.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts saved in reports/figures/")
