# ⚡ Electricity Consumption Forecasting Using Machine Learning

## 📌 Project Overview

This project focuses on forecasting electricity consumption for the next hour using Machine Learning techniques.

The goal is to analyze historical electricity consumption patterns, engineer meaningful time-series features, and compare different regression models to identify an effective forecasting approach.

## 🎯 Project Objectives

- Forecast electricity consumption one hour ahead.
- Analyze historical electricity consumption patterns.
- Apply data preprocessing and feature engineering techniques.
- Train and compare multiple Machine Learning models.
- Evaluate model performance using regression and classification metrics.

## 📊 Dataset Description

The project uses hourly electricity consumption and production data.

The dataset includes electricity-related variables such as:

- Electricity Consumption
- Electricity Production
- Nuclear Energy
- Wind Energy
- Hydroelectric Energy
- Solar Energy
- Coal
- Oil and Gas
- Biomass

The raw dataset is expected to be provided separately as `Electricity.csv`.

## ⚙️ Project Workflow

### 1. Data Cleaning
- Convert timestamps into datetime format.
- Remove duplicate records.
- Handle repeated timestamps.
- Create a complete hourly timeline.
- Inspect missing values and negative readings.

### 2. Feature Engineering

Several features were created to improve forecasting performance:

- Time-based features: Hour, Day, Month, and Day of Week.
- Cyclical features using Sine and Cosine transformations.
- Lag features: 1-hour, 24-hour, and 168-hour.
- Rolling averages: 24-hour and 168-hour.
- Target variable: Electricity consumption after one hour.

### 3. Data Splitting

The dataset was divided chronologically into:
- 80% Training Data
- 20% Testing Data

A chronological split was used to preserve the time-series order and avoid random mixing of future and past observations.

### 4. Machine Learning Models

The following models were implemented:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

### 5. Model Evaluation

Regression performance was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Additionally, predicted consumption values were categorized into three levels:

- Low Consumption
- Medium Consumption
- High Consumption

Classification performance was evaluated using Accuracy, Confusion Matrix, and Classification Report.

## 🏆 Results

The following results were obtained from the project's test evaluation:

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 121.228 | 156.441 | 0.9721 |
| Decision Tree | 105.385 | 141.527 | 0.9772 |
| Random Forest | 87.805 | 117.441 | 0.9843 |

**Best Performing Model:** Tuned Random Forest Regressor.

The Random Forest model achieved the best reported regression performance among these three models.

Its classification accuracy for Low, Medium, and High consumption levels was approximately 93.7%.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## 📁 Project Structure

```text
Electricity-Consumption-Forecasting/
│
├── Data Cleaning.py
├── Feature Engineering.py
├── data spliting.py
├── linear.py
├── tree.py
├── Random Forest.py
├── gradient.py
├── test data.py
├── README.md
└── requirements.txt
```

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/Ahmedmo774/Electricity-Consumption-Forecasting.git
```

### 2. Navigate to the Project Directory

```bash
cd Electricity-Consumption-Forecasting
```

### 3. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 4. Add the Dataset

Place the original dataset in the project directory and name it:

`Electricity.csv`

### 5. Run the Scripts in Order

```bash
python "Data Cleaning.py"
python "Feature Engineering.py"
python "data spliting.py"
```

Then run the desired model:

```bash
python linear.py
python tree.py
python "Random Forest.py"
python gradient.py
```

## 👨‍💻 Author

**Ahmed Mohamed**

Artificial Intelligence Engineering Student

GitHub: [Ahmedmo774](https://github.com/Ahmedmo774)

---

*This project was developed as part of an academic Machine Learning project.* 
