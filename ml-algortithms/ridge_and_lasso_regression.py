import numpy as np

from sklearn.linear_model import Ridge, Lasso		# Ridge -> L2 regularization, Lasso -> L1 regularization
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

X = np.array([[1400, 3], [1600, 4], [1700, 3], [1875, 4], [1100, 2], [1550, 3], [2350, 4], [2450, 4]])
y = np.array([245000, 312000, 279000, 308000, 199000, 219000, 405000, 324000])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ridge regression
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)
ridge_pred = ridge_model.predict(X_test)

ridge_rmse = root_mean_squared_error(ridge_pred, y_test)
print("Ridge Regression")
print("Root Mean Square Error: ", ridge_rmse)
print("Predicted Values:", ridge_pred)

# lasso regression
lasso_model = Lasso(alpha=1.0)
lasso_model.fit(X_train, y_train)
lasso_pred = lasso_model.predict(X_test)

lasso_rmse = root_mean_squared_error(lasso_pred, y_test) 
print("Lasso Regression")
print("Root Mean Square Error:", lasso_rmse)
print("Predicted Values: ", lasso_pred)