import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, root_mean_squared_error

# Sample data ; 	house_size & no. of rooms		vs		 house_price
X = np.array([[1400, 3], [1600, 4], [1700, 3], [1875, 4], [1100, 2], [1550, 3], [2350, 4], [2450, 4]])	# 	size 		Scikit-learn expects inputs to be a 2D array
y = np.array([245000, 312000, 279000, 308000, 199000, 219000, 405000, 324000])	# 	price		Only one dimension because it's the target values.

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("Predicted Values:", y_pred)