
import pandas as pd
import numpy as np

# 1. Load Dataset
df = pd.read_csv("Electricity.csv")

# 2. Convert DateTime
df["DateTime"] = pd.to_datetime(
    df["DateTime"],
    errors="coerce"
)

df = df.dropna(subset=["DateTime"])

# 3. Save Original Statistics
print("Original Shape:", df.shape)
print("Exact Duplicates:", df.duplicated().sum())
print("Duplicate Dates:", df["DateTime"].duplicated().sum())

# 4. Remove Exact Duplicates
df = df.drop_duplicates()

# 5. Aggregate Repeated Timestamps
numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

df = df.groupby("DateTime")[numeric_cols].mean()

# 6. Sort by DateTime
df = df.sort_index()

# 7. Create Complete Hourly Timeline
full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="h"
)

df = df.reindex(full_index)

df.index.name = "DateTime"

# 8. Check Missing Timestamps
print("\nCleaned Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print(
    "\nMissing Hourly Records:",
    df["Consumption"].isnull().sum()
)

print("\nDuplicate Dates After Cleaning:")
print(df.index.duplicated().sum())

# 9. Inspect Negative Wind Values
print("\nNegative Wind Values:")
print(df[df["Wind"] < 0][["Wind"]])

# 10. Save Cleaned Dataset
df.to_csv("Electricity_Cleaned.csv")

print("\nDataset Cleaning Completed!")
