
import pandas as pd

# 1. Load Featured Dataset
df = pd.read_csv("Electricity_Featured.csv")

# 2. Convert Dates
df["DateTime"] = pd.to_datetime(df["DateTime"])
df["target_time"] = pd.to_datetime(df["target_time"])

# 3. Sort Chronologically
df = df.sort_values("DateTime").reset_index(drop=True)

# 4. Define Target
target = "target_next_1h"

# 5. Define Features
drop_cols = [
    "DateTime",
    "target_time",
    "target_next_1h",
    "Consumption"
]

X = df.drop(columns=drop_cols)
y = df[target]

# 6. Chronological Split
split_index = int(len(df) * 0.8)

# Leave one row gap to prevent target overlap
X_train = X.iloc[:split_index - 1]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index - 1]
y_test = y.iloc[split_index:]

# 7. Check Shapes
print("Features Shape:", X.shape)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nTraining Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# 8. Check Date Ranges
print("\nTraining Starts:", df["DateTime"].iloc[0])
print("Training Ends:", df["DateTime"].iloc[split_index - 2])

print("\nTesting Starts:", df["DateTime"].iloc[split_index])
print("Testing Ends:", df["DateTime"].iloc[-1])

print("\nLast Training Target Time:", 
      df["target_time"].iloc[split_index - 2])

print("First Testing Date:",
      df["DateTime"].iloc[split_index])

# 9. Save Train and Test
train_data = df.iloc[:split_index - 1].copy()
test_data = df.iloc[split_index:].copy()

train_data.to_csv("Electricity_train.csv", index=False)
test_data.to_csv("Electricity_test.csv", index=False)

print("\nTrain and Test Datasets Saved Successfully!")
