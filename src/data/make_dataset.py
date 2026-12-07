# """
# make_dataset.py - Data Ingestion Script

# Loads the full flights.csv dataset (300k rows), extracts a random sample of 5,000 rows,
# and saves it to data/raw/flights_sample.csv for development and debugging.

# The 5,000-row sample constraint saves VRAM during EDA, training, and testing phases.
# """

# import pandas as pd
# import os

# # Configuration
# INPUT_DATA_PATH = "flights.csv"
# OUTPUT_DATA_PATH = "data/raw/flights_sample.csv"
# SAMPLE_SIZE = 5000
# RANDOM_SEED = 42


# def main():
#     """Load full dataset, sample 5000 rows, and save to data/raw/."""
#     # Load the full dataset
#     print(f"Loading data from {INPUT_DATA_PATH}...")
#     df_full = pd.read_csv(INPUT_DATA_PATH)
#     print(f"Full dataset shape: {df_full.shape}")

#     # Check if sample size is valid
#     if SAMPLE_SIZE >= df_full.shape[0]:
#         print(f"Sample size ({SAMPLE_SIZE}) >= full dataset size ({df_full.shape[0]}). Using full dataset.")
#         df_sample = df_full.copy()
#     else:
#         # Random sample of 5,000 rows
#         df_sample = df_full.sample(n=SAMPLE_SIZE, random_state=RANDOM_SEED)
#         print(f"Sampled {len(df_sample)} rows from full dataset.")

#     # Ensure output directory exists
#     os.makedirs(os.path.dirname(OUTPUT_DATA_PATH), exist_ok=True)

#     # Save the sample dataset
#     df_sample.to_csv(OUTPUT_DATA_PATH, index=False)
#     print(f"Sample dataset saved to {OUTPUT_DATA_PATH}")

#     # Print basic info about the sample
#     print(f"\nSample dataset info:")
#     print(f"  Shape: {df_sample.shape}")
#     print(f"  Columns: {list(df_sample.columns)}")
#     print(f"  Missing values:\n{df_sample.isnull().sum()}")


# if __name__ == "__main__":
#     main()

"""
make_dataset.py - Data Ingestion Script (FULL DATASET)

Loads the full flights.csv dataset (300k rows) and saves it to 
data/raw/flights_sample.csv. 
Note: The output filename is kept as 'flights_sample.csv' to ensure 
downstream scripts (eda, build_features) don't break due to path changes.
"""

import pandas as pd
import os

# Configuration
INPUT_DATA_PATH = "flights.csv"
OUTPUT_DATA_PATH = "data/raw/flights_sample.csv"

def main():
    """Load full dataset and save it to data/raw/."""
    # Load the full dataset
    print(f"Loading data from {INPUT_DATA_PATH}...")
    df_full = pd.read_csv(INPUT_DATA_PATH)
    print(f"Dataset shape: {df_full.shape}")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_DATA_PATH), exist_ok=True)

    # Save the FULL dataset (overwriting the old 5k sample)
    df_full.to_csv(OUTPUT_DATA_PATH, index=False)
    print(f"Full dataset (300k rows) successfully saved to {OUTPUT_DATA_PATH}")

if __name__ == "__main__":
    main()