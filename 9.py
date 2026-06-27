# Random Forest Implementation with Manual Prediction
# Step 1: Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
# Step 2: Load dataset
data = load_iris()
X = data.data
y = data.target
target_names = data.target_names
# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)
# Step 4: Create Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
# Step 5: Train model
model.fit(X_train, y_train)
# Step 6: Make predictions on test data
y_pred = model.predict(X_test)
# Step 7: Print Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Step 8: Print Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# Step 9: Print Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy of the model:", accuracy)

