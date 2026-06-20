import pandas as pd
from pathlib import Path

# Load the dataset — path is resolved relative to this script's location
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "credit_data.csv"
df = pd.read_csv(DATA_PATH)

# Display basic information
print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)
