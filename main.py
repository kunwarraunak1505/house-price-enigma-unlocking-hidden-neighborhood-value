import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Generate synthetic data
np.random.seed(42)
n_samples = 50
house_size = np.random.randint(500, 3000, n_samples)
neighborhood_score = np.random.rand(n_samples) * 10  # Score from 0 to 10
crime_rate = np.random.rand(n_samples) * 5 # Crime rate from 0 to 5
school_rating = np.random.randint(1, 11, n_samples) # School rating from 1 to 10
price = 100000 + 100 * house_size - 50000 * crime_rate + 20000 * school_rating + 5000 * neighborhood_score + np.random.normal(0, 50000, n_samples)

data = {
    'house_size': house_size,
    'neighborhood_score': neighborhood_score,
    'crime_rate': crime_rate,
    'school_rating': school_rating,
    'price': price
}

df = pd.DataFrame(data)

# Feature Engineering (Example: Interaction term)
df['school_neighborhood'] = df['school_rating'] * df['neighborhood_score']

# Prepare data for modeling
X = df[['house_size', 'neighborhood_score', 'crime_rate', 'school_rating', 'school_neighborhood']]
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")

#Identifying undervalued houses (example - requires more sophisticated analysis in real-world scenarios)
df['predicted_price'] = model.predict(X)
df['price_difference'] = df['price'] - df['predicted_price']
df['undervalued'] = df['price_difference'] < -10000 #Example threshold, adjust as needed.

print("\nUndervalued Houses:")
print(df[df['undervalued']])

#Note: This is a simplified example.  A robust model would require significantly more data, feature engineering, and model selection/tuning.  Error handling and data cleaning are also crucial in real-world applications.