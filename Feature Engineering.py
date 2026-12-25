
import pandas as pd
import numpy as np

# 1. Load Cleaned Dataset
df = pd.read_csv(
    "Electricity_Cleaned.csv",
    parse_dates=["DateTime"],
    index_col="DateTime"
)

df = df.sort_index()

# 2. Create Time Features
df["hour"] = df.index.hour
df["day"] = df.index.day
df["month"] = df.index.month
df["day_of_week"] = df.index.dayofweek
df["day_of_year"] = df.index.dayofyear

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# 3. Cyclical Features
df["hour_sin"] = np.sin(
    2 * np.pi * df["hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour"] / 24
)

df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_week"] / 7
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_week"] / 7
)

# 4. Current Consumption
df["consumption_now"] = df["Consumption"]

# 5. Lag Features
df["lag_1"] = df["Consumption"].shift(1)
df["lag_24"] = df["Consumption"].shift(24)
df["lag_168"] = df["Consumption"].shift(168)

# 6. Rolling Mean Features
# Includes current hour because prediction is for the next hour
df["rolling_mean_24h"] = (
    df["Consumption"].rolling(window=24).mean()
)

df["rolling_mean_168h"] = (
    df["Consumption"].rolling(window=168).mean()
)

# 7. Future Target: Consumption After One Hour
df["target_next_1h"] = df["Consumption"].shift(-1)

# 8. Target Timestamp
df["target_time"] = (
    df.index + pd.Timedelta(hours=1)
)

# 9. Check Missing Values Before Removing
print("Missing Values Before Cleaning:")
print(df.isnull().sum())

# 10. Remove Rows With Missing Features or Target
df_fe = df.dropna().copy()

# 11. Save Featured Dataset
df_fe.index.name = "DateTime"

df_fe.reset_index().to_csv(
    "Electricity_Featured.csv",
    index=False
)

# 12. Final Information
print("\nFinal Dataset Shape:")
print(df_fe.shape)

print("\nFeatures:")
print(df_fe.columns.tolist())

print("\nMissing Values After Cleaning:")
print(df_fe.isnull().sum().sum())

print("\nFeature Engineering Completed!")
