#Task 1: Create Dataset & Train Model

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Set seed for reproducibility
np.random.seed(42)

# Create synthetic dataset (50+ records)
n = 60
area_sqft = np.random.randint(500, 3000, n)
num_bedrooms = np.random.randint(1, 5, n)
age_years = np.random.randint(0, 30, n)

# Generate target with some noise
price_lakhs = (
    0.05 * area_sqft + 
    5 * num_bedrooms - 
    0.3 * age_years + 
    np.random.normal(0, 5, n)
)

# Create DataFrame
df = pd.DataFrame({
    'area_sqft': area_sqft,
    'num_bedrooms': num_bedrooms,
    'age_years': age_years,
    'price_lakhs': price_lakhs
})

# Features & target
X = df[['area_sqft', 'num_bedrooms', 'age_years']]
y = df['price_lakhs']

# Train model
model = LinearRegression()
model.fit(X, y)

# Print intercept and coefficients
print("Intercept:", model.intercept_)
print("Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef}")

# Predictions
y_pred = model.predict(X)

# Display first 5 actual vs predicted
result = pd.DataFrame({
    'Actual': y.head(),
    'Predicted': y_pred[:5]
})
print("\nFirst 5 Actual vs Predicted:")
print(result)



#Task 2: Evaluation Metrics

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Calculate metrics
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
r2 = r2_score(y, y_pred)

print("\nEvaluation Metrics:")
print("MAE:", mae)
print("RMSE:", rmse)
print("R²:", r2)


#Task 3: Residuals & Histogram

import matplotlib.pyplot as plt

# Compute residuals
residuals = y - y_pred

# Plot histogram
plt.figure()
plt.hist(residuals, bins=15)
plt.title("Histogram of Residuals")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.show()
