
from datasets import load_dataset
import pandas as pd
from pathlib import Path

# Create dataset directory
output_dir = Path("dataset/raw")
output_dir.mkdir(parents=True, exist_ok=True)

print("Downloading Yelp Polarity dataset...")

# Load the dataset
dataset = load_dataset("fancyzhx/yelp_polarity")

# Save training and test data as CSV
for split in ["train", "test"]:
    df = dataset[split].to_pandas()

    output_file = output_dir / f"{split}.csv"
    df.to_csv(output_file, index=False)

    print(f"\n{split.upper()} saved successfully")
    print(f"Rows: {len(df)}")
    print(f"File: {output_file}")

print("\nDataset download completed!")
