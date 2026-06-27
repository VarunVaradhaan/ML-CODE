import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
data = pd.read_csv('play_tennis.csv')
print(data)
data = data.fillna(data.mode().iloc[0])
le = LabelEncoder()
for col in data.columns:
    data[col] = le.fit_transform(data[col])
print(data)
X = data.iloc[:, :-1]
y = data.iloc[:, -1]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)
model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Predictions:", y_pred)
print("Actual:", list(y_test))
print("Accuracy:", round(accuracy * 100, 2), "%")
