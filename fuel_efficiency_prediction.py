# Fuel Efficiency Prediction Project

# -----------------------------
# Step 1: Import libraries
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# Step 2: Load dataset
# -----------------------------
# Replace the path with your dataset filename
data = pd.read_csv("auto_mpg.csv")

print("First 5 rows of dataset:")
print(data.head())

# -----------------------------
# Step 3: Data Cleaning
# -----------------------------
# Replace missing ? with NaN
data.replace("?", np.nan, inplace=True)

# Convert columns to numeric
data["horsepower"] = pd.to_numeric(data["horsepower"])

# Drop rows with missing values
data.dropna(inplace=True)

# -----------------------------
# Step 4: Select features and target
# -----------------------------
X = data[["cylinders","displacement","horsepower","weight","acceleration","model year"]]
y = data["mpg"]

# -----------------------------
# Step 5: Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 6: Train Models
# -----------------------------
# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

# Random Forest (better)
rf = RandomForestRegressor()
rf.fit(X_train, y_train)

# -----------------------------
# Step 7: Predictions
# -----------------------------
y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)

# -----------------------------
# Step 8: Evaluate models
# -----------------------------
print("\nLinear Regression Results:")
print("MAE:", mean_absolute_error(y_test, y_pred_lr))
print("MSE:", mean_squared_error(y_test, y_pred_lr))
print("R2 Score:", r2_score(y_test, y_pred_lr))

print("\nRandom Forest Results:")
print("MAE:", mean_absolute_error(y_test, y_pred_rf))
print("MSE:", mean_squared_error(y_test, y_pred_rf))
print("R2 Score:", r2_score(y_test, y_pred_rf))

# -----------------------------
# Step 9: Predict for new car
# -----------------------------
sample = [[4, 140, 90, 2500, 15, 80]]
prediction = rf.predict(sample)
print("\nPredicted MPG for new car:", prediction[0])
