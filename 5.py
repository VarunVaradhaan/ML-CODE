# kNN Classification with Classification Report (Iris Dataset)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# 1. Load dataset
iris = load_iris()
X = iris.data
print("Input",X[0:5])
y = iris.target
# 2. Split dataset (Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,test_size=0.3,stratify=y,random_state=42
)
# 3. Create kNN model
#model = KNeighborsClassifier(n_neighbors=5)
model = RandomForestClassifier(n_estimators=100, random_state=42)
# 4. Train model
model.fit(X_train, y_train)
# 5. Predict test data
y_pred = model.predict(X_test)
# 6. Print Correct and Wrong Predictions
#print("\nCORRECT PREDICTIONS:\n")
correct = 0
wrong = 0
for i in range(len(y_test)):
    actual = iris.target_names[y_test[i]]
    predicted = iris.target_names[y_pred[i]]
    if y_test[i] == y_pred[i]:
        correct += 1
        print("Actual:", actual, "| Predicted:", predicted)
#print("\nWRONG PREDICTIONS:\n")
for i in range(len(y_test)):
    actual = iris.target_names[y_test[i]]
    predicted = iris.target_names[y_pred[i]]

    if y_test[i] != y_pred[i]:
        wrong += 1
        print("Actual:", actual, "| Predicted:", predicted)
# 7. Accuracy
accuracy = (correct / len(y_test)) * 100
print("\nTotal Test Samples:", len(y_test))
print("Correct:", correct)
print("Wrong:", wrong)
print("Accuracy: {:.2f}%".format(accuracy))
# 8. Confusion Matrix
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))
# 9. Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
# ----------- Manual Input Prediction --------------
print("\nEnter flower measurements to predict Iris species")
sepal_length = float(input("Sepal Length (cm): "))
sepal_width  = float(input("Sepal Width (cm): "))
petal_length = float(input("Petal Length (cm): "))
petal_width  = float(input("Petal Width (cm): "))
sample = [[sepal_length, sepal_width, petal_length, petal_width]]
prediction = model.predict(sample)
species = iris.target_names[prediction[0]]
print("\nPredicted Iris Species:", species)
