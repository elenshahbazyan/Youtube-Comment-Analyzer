"""
Debug script to check dataset loading
"""

import pandas as pd
import sys

print("Dataset Debugging Script")
print("=" * 60)

# Path to your dataset
DATA_PATH = 'data/raw/training.1600000.processed.noemoticon.csv'

print(f"\nReading from: {DATA_PATH}")

try:
    # First check first 1000 rows
    print("\n[1] Checking FIRST 1000 rows...")
    column_names = ['polarity', 'id', 'date', 'query', 'user', 'text']

    df_first = pd.read_csv(
        DATA_PATH,
        encoding='latin-1',
        names=column_names,
        nrows=1000
    )

    print(f"Polarity values in first 1000: {df_first['polarity'].unique()}")
    print(df_first['polarity'].value_counts())

    # Now check middle of file
    print("\n[2] Checking rows 800,000-801,000 (middle of dataset)...")
    df_middle = pd.read_csv(
        DATA_PATH,
        encoding='latin-1',
        names=column_names,
        skiprows=800000,
        nrows=1000
    )

    print(f"Polarity values in middle: {df_middle['polarity'].unique()}")
    print(df_middle['polarity'].value_counts())

    # Check last rows by reading entire file length first
    print("\n[3] Counting total rows in dataset...")
    total_rows = sum(1 for _ in open(DATA_PATH, 'r', encoding='latin-1'))
    print(f"Total rows in file: {total_rows:,}")

    print(f"\n[4] Checking LAST 1000 rows...")
    df_last = pd.read_csv(
        DATA_PATH,
        encoding='latin-1',
        names=column_names,
        skiprows=range(1, total_rows-1000),
        nrows=1000
    )

    print(f"Polarity values in last 1000: {df_last['polarity'].unique()}")
    print(df_last['polarity'].value_counts())

    print("\n" + "=" * 60)
    print("FULL DATASET ANALYSIS")
    print("=" * 60)

    print("\n⚠️ The Sentiment140 dataset is organized as:")
    print("  - First 800,000 rows: Negative tweets (polarity=0)")
    print("  - Last 800,000 rows: Positive tweets (polarity=4)")

    print("\n💡 SOLUTION:")
    print("  When loading samples, we need to sample from the ENTIRE")
    print("  dataset, not just the first N rows!")

    if all(v == 0 for v in [df_first['polarity'].unique()[0]]):
        print("\n✓ Confirmed: First rows are all negative (0)")

    if 4 in df_last['polarity'].unique():
        print("✓ Confirmed: Last rows contain positive tweets (4)")
    else:
        print("❌ WARNING: Even last rows don't have polarity=4")
        print("   Your dataset file might be corrupted or incomplete!")

except FileNotFoundError:
    print(f"\n❌ ERROR: File not found at {DATA_PATH}")
    sys.exit(1)

except Exception as e:
    print(f"\n❌ ERROR: {str(e)}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("DEBUGGING COMPLETE")
print("=" * 60)