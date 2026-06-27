import numpy as np
from sklearn import datasets
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# -------------------------------
# 1. Load Dataset
# -------------------------------
iris = datasets.load_iris()
X = iris.data
y = iris.target.reshape(-1, 1)
# One-Hot Encoding
encoder = OneHotEncoder()
y = encoder.fit_transform(y).toarray()
# Fixed train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,test_size=0.2,random_state=42
)
# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# -------------------------------
# 2. Sigmoid Function
# -------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
# -------------------------------
# 3. Network Initialization
# -------------------------------
np.random.seed(1)
input_neurons = 4
hidden_neurons = 5
output_neurons = 3
W1 = np.random.uniform(-1, 1, (input_neurons, hidden_neurons))
W2 = np.random.uniform(-1, 1, (hidden_neurons, output_neurons))
b1 = np.random.uniform(-1, 1, hidden_neurons)
b2 = np.random.uniform(-1, 1, output_neurons)
learning_rate = 0.1
epochs = 1000
# -------------------------------
# 4. Training
# -------------------------------
for epoch in range(epochs):
    for x, t in zip(X_train, y_train):

        # Forward Pass
        hidden_output = sigmoid(np.dot(x, W1) + b1)
        final_output = sigmoid(np.dot(hidden_output, W2) + b2)

        # Backpropagation
        delta_output = final_output * (1 - final_output) * (t - final_output)

        delta_hidden = (
            hidden_output
            * (1 - hidden_output)
            * np.dot(W2, delta_output)
        )

        # Weight Updates
        W2 += learning_rate * np.outer(hidden_output, delta_output)
        W1 += learning_rate * np.outer(x, delta_hidden)

        # Bias Updates
        b2 += learning_rate * delta_output
        b1 += learning_rate * delta_hidden

    if epoch % 100 == 0:
        loss = np.mean(np.abs(t - final_output))
        print(f"Epoch {epoch}, Loss: {loss:.6f}")

# -------------------------------
# 5. Testing
# -------------------------------
correct = 0
for x, t in zip(X_test, y_test):

    hidden_output = sigmoid(np.dot(x, W1) + b1)
    final_output = sigmoid(np.dot(hidden_output, W2) + b2)

    predicted = np.argmax(final_output)
    actual = np.argmax(t)

    if predicted == actual:
        correct += 1

accuracy = correct / len(X_test)
print("\nAccuracy:", accuracy)