# 🚕 Taxi Fare Prediction using Machine Learning

This project predicts **New York City taxi fares** using **machine learning techniques**.  
The goal is to accurately estimate the fare amount based on trip details such as pickup/drop-off locations, time, and passenger count.

---

## 🧠 Problem Statement

### 🎯 Objective
To predict the **fare amount** for taxi rides based on:
- Pickup and drop-off coordinates  
- Pickup datetime  
- Passenger count  

### 💡 Importance
Accurate fare predictions can:
- Help taxi companies optimize pricing strategies  
- Improve transparency for customers  
- Support demand-based surge pricing and resource allocation  

### 🗂️ Dataset Description
The dataset contains:
- **pickup_datetime** → timestamp of ride start  
- **pickup_longitude / pickup_latitude**  
- **dropoff_longitude / dropoff_latitude**  
- **passenger_count**  
- **fare_amount** (target variable)

### ⚠️ Problem
Traditional distance-based fare estimation fails to account for time and location variations.  
Hence, a **machine learning regression model** was developed for better accuracy.

---

## ⚙️ Approach

### 🔹 Step 1: Data Preprocessing
- Converted `pickup_datetime` into:
  - `hour` (to capture rush hours)
  - `day` (weekday/weekend trends)
- Removed missing or invalid data
- Filtered out unrealistic fares (`<0` or `>200`)

### 🔹 Step 2: Feature Selection
Selected key features influencing fares:
["pickup_longitude", "pickup_latitude", "dropoff_longitude",
"dropoff_latitude", "passenger_count", "hour", "day"]

yaml
Copy code

### 🔹 Step 3: Model Selection
- Used **XGBoost Regressor**, a fast and powerful gradient boosting algorithm
- Tuned parameters: learning rate, number of estimators, and max depth

### 🔹 Step 4: Train-Test Split
- Training data: 80%
- Validation data: 20%

---

## 🧩 Code Review & Visualizations

### 🔑 Key Code Steps
```python
from xgboost import XGBRegressor
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)
📊 Visualizations
Plot	Description
Distribution of Fare Amount	Shows fare spread and outliers
Average Fare by Hour	Identifies peak hours and rush times
Feature Importance	Highlights which features most influence predictions

python
Copy code
sns.histplot(train_df['fare_amount'], bins=50, kde=True)
sns.lineplot(x='hour', y='fare_amount', data=train_df)
from xgboost import plot_importance
plot_importance(model)
📈 Results & Submission
✅ Performance Metrics
RMSE (Root Mean Squared Error): ≈ 3.20

R² Score: ≈ 0.82
(Lower RMSE → better accuracy)

📤 Submission
python
Copy code
test_preds = model.predict(test_df[features])
submission = pd.DataFrame({'key': test_df['key'], 'fare_amount': test_preds})
submission.to_csv('submission.csv', index=False)
💬 Observation
The model accurately captures the relationship between fare amount and trip details.

It generalizes well across time and location-based variations.

🏁 Conclusion
The XGBoost Regression model successfully predicts taxi fares with strong accuracy.

Demonstrates the real-world power of ML in transportation analytics.

🎓 Learning Outcomes
Gained experience in preprocessing and feature engineering

Understood how to interpret model metrics and feature importance

Practiced ML model evaluation and Kaggle submission workflow

🚀 Future Improvements
Add distance calculation from coordinates (Haversine formula)

Incorporate weather and traffic data

Apply hyperparameter tuning (Optuna / GridSearchCV)

🧾 Repository Structure
kotlin
Copy code
├── data/
│   ├── train.csv
│   ├── test.csv
├── notebooks/
│   ├── Taxi_Fare_Prediction.ipynb
├── visuals/
│   ├── fare_distribution.png
│   ├── hourly_fare.png
│   ├── feature_importance.png
├── submission.csv
├── README.md
└── requirements.txt
🔗 Resources
Kaggle Competition: NYC Taxi Fare Prediction

Coursera Specialization: Machine Learning with TensorFlow on GCP

Author: Devaguru Nanduri

🧰 Tech Stack
Python

Pandas, NumPy, Seaborn, Matplotlib

Scikit-learn

XGBoost

Kaggle API
