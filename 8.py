#Import libraries
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target
# Step 1: Split dataset into Training (70%) and Temporary (30%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.60, random_state=42
)
# Step 2: Split Temporary data into Validation (15%) and Testing (15%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)
# Print dataset sizes
print("Training data size:", len(X_train))
print("Validation data size:", len(X_val))
print("Testing data size:", len(X_test))
# Step 3: Create SVM model
model = SVC(kernel='linear')
# Step 4: Perform 5-Fold Cross Validation on Training Data
cv_scores = cross_val_score(model, X_train, y_train, cv=5)
print("CV SCORE:",cv_scores)
# Step 5: Train model on full training data
model.fit(X_train, y_train)
# Step 6: Validate model using Validation data
y_val_pred = model.predict(X_val)
val_accuracy = accuracy_score(y_val, y_val_pred)
print("\nValidation Accuracy:", val_accuracy)
# Step 7: Final Testing
y_test_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_test_pred)
print("\nTesting Accuracy:", test_accuracy)
# Step 8: Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))
