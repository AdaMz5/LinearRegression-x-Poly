import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
Y = np.array([12, 51, 144, 315, 588])  # 4x³ + 3x² + 2x + 3


poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)

# Training
model = LinearRegression()
model.fit(X_poly, Y)


X_test = np.array([1]).reshape(-1, 1)
X_test_poly = poly.transform(X_test)
prediction = model.predict(X_test_poly)

print("Prediction for X:", round(prediction[0], 2))
