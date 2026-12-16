import pandas as pd

train = pd.read_csv("dataset/raw/train.csv")
test = pd.read_csv("dataset/raw/test.csv")

print("===== TRAIN DATASET =====")
print("Shape:", train.shape)
print("\nColumns:")
print(train.columns.tolist())
print("\nLabel distribution:")
print(train["label"].value_counts())
print("\nFirst examples:")
print(train.head())

print("\n===== TEST DATASET =====")
print("Shape:", test.shape)
print("\nLabel distribution:")
print(test["label"].value_counts())