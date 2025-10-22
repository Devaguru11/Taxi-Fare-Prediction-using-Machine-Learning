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
