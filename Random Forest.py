
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report,
    accuracy_score
)

# 1. Load Data
train = pd.read_csv("Electricity_train.csv")
test = pd.read_csv("Electricity_test.csv")

# 2. Features
features = [
    "hour", "day", "month", "day_of_week",
    "day_of_year", "is_weekend",
    "hour_sin", "hour_cos",
    "day_sin", "day_cos",
    "consumption_now",
    "lag_1", "lag_24", "lag_168",
    "rolling_mean_24h", "rolling_mean_168h"
]

target = "target_next_1h"

X_train = train[features]
X_test = test[features]

y_train = train[target]
y_test = test[target]

# 3. Build Tuned Random Forest
model = RandomForestRegressor(
    n_estimators=150,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=2,
    max_features=0.7,
    random_state=42,
    n_jobs=-1
)

# 4. Train
model.fit(X_train, y_train)

# 5. Predict
y_pred = model.predict(X_test)

# 6. Regression Evaluation
print("========== REGRESSION RESULTS ==========")

print("\nMAE:")
print(round(mean_absolute_error(y_test, y_pred), 3))

print("\nRMSE:")
print(round(np.sqrt(mean_squared_error(y_test, y_pred)), 3))

print("\nR2 Score:")
print(round(r2_score(y_test, y_pred), 4))

# 7. Classification Thresholds
low_threshold = y_train.quantile(0.33)
high_threshold = y_train.quantile(0.66)

def classify_consumption(values):
    return pd.cut(
        values,
        bins=[
            -np.inf,
            low_threshold,
            high_threshold,
            np.inf
        ],
        labels=["Low", "Medium", "High"],
        include_lowest=True
    )

y_test_class = classify_consumption(y_test)
y_pred_class = classify_consumption(y_pred)

# 8. Confusion Matrix
print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test_class,
    y_pred_class,
    labels=["Low", "Medium", "High"]
))

# 9. Classification Report
print("\nClassification Report:")

print(classification_report(
    y_test_class,
    y_pred_class,
    labels=["Low", "Medium", "High"],
    zero_division=0
))

# 10. Accuracy
print("\nClassification Accuracy:")

print(round(
    accuracy_score(y_test_class, y_pred_class),
    4
))
