import pandas as pd

FILES = {
    "TRAIN": "dataset/raw/train.csv",
    "TEST": "dataset/raw/test.csv"
}

for name, path in FILES.items():
    print(f"\n{'=' * 50}")
    print(f"{name} DATASET AUDIT")
    print("=" * 50)

    df = pd.read_csv(path)

    print("Shape:", df.shape)

    # Missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Empty texts
    empty_texts = df["text"].fillna("").str.strip().eq("").sum()
    print("\nEmpty texts:", empty_texts)

    # Duplicates
    print("Duplicate rows:", df.duplicated().sum())
    print("Duplicate texts:", df["text"].duplicated().sum())

    # Text lengths
    lengths = df["text"].fillna("").str.len()

    print("\nText length statistics:")
    print(lengths.describe())

    print("\nLabel distribution:")
    print(df["label"].value_counts().sort_index())

print("\nDataset audit completed!")