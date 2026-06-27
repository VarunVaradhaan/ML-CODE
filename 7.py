# Locally Weighted Regression using Wine Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# Load dataset
data = pd.read_csv("Wine.csv")
# Select X and Y values
X = data.iloc[:, 0].values.astype(float)
Y = data.iloc[:, 1].values.astype(float)
# Bandwidth
tau = 0.5
# LWR Function
def lwlr(test_point, X, Y, tau):
    m = len(X)
    W = np.eye(m)
    for i in range(m):
        diff = test_point - X[i]
        W[i, i] = np.exp(-(diff ** 2) / (2 * tau ** 2))
    X_bias = np.c_[np.ones(m), X]
    theta = np.linalg.pinv(
        X_bias.T @ W @ X_bias
    ) @ X_bias.T @ W @ Y
    test_bias = np.array([1, test_point])
    prediction = test_bias @ theta
    return prediction
# Predict values
Y_pred = []
for point in X:
    Y_pred.append(
        lwlr(point, X, Y, tau)
    )
# Sort for smooth graph
sort = np.argsort(X)
X_sorted = X[sort]
Y_sorted = np.array(Y_pred)[sort]
# Plot graph
plt.style.use("ggplot")
plt.scatter(
    X,Y,color="teal",label="Data"
)
plt.plot(
    X_sorted,Y_sorted,color="darkred",linewidth=2,label="LWR Curve"
)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Locally Weighted Regression")
plt.legend()
plt.show()