
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
df = pd.read_csv("Electricity.csv")

# 2. Clean Column Names
df.columns = df.columns.str.strip()

# 3. Convert DateTime
df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")

# 4. Sort Data by Time
df = df.sort_values("DateTime").reset_index(drop=True)

# 5. Basic Information
print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== FIRST 10 ROWS ==========")
print(df.head(10))

print("\n========== DATASET INFO ==========")
df.info()

# 6. Check Missing Values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# 7. Check Duplicates
print("\n========== DUPLICATES ==========")
print("Duplicate Rows:", df.duplicated().sum())

print("Duplicate Dates:", df["DateTime"].duplicated().sum())

# 8. Statistical Analysis
print("\n========== STATISTICAL DESCRIPTION ==========")
print(df.describe())

# 9. Check Time Range
print("\n========== DATE RANGE ==========")
print("Start Date:", df["DateTime"].min())
print("End Date:", df["DateTime"].max())

# 10. Check Time Intervals
print("\n========== TIME INTERVALS ==========")
print(df["DateTime"].diff().value_counts().head(10))

# 11. Consumption Distribution
print("\n========== CONSUMPTION ==========")
print(df["Consumption"].describe())

# 12. Plot Electricity Consumption
plt.figure(figsize=(14, 5))

plt.plot(df["DateTime"], df["Consumption"])

plt.title("Electricity Consumption Over Time")
plt.xlabel("Date")
plt.ylabel("Consumption (MW)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 13. Consumption Distribution
plt.figure(figsize=(8, 5))

sns.histplot(df["Consumption"], bins=40, kde=True)

plt.title("Electricity Consumption Distribution")
plt.xlabel("Consumption")
plt.tight_layout()
plt.show()
