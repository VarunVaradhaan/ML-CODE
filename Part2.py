# ==================================================
# ADA BOOST SPAM EMAIL CLASSIFIER
# ==================================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ==================================================
# STEP 1 : LOAD DATASET
# ==================================================

data = pd.read_csv("spam_100_updated.csv")

print("\nDATASET SHAPE")
print(data.shape)

print("\nFIRST 5 RECORDS")
print(data.head())

# ==================================================
# STEP 2 : CHECK MISSING VALUES
# ==================================================

print("\nMISSING VALUES")
print(data.isnull().sum())

data.fillna(0, inplace=True)

# ==================================================
# STEP 3 : FEATURES AND TARGET
# ==================================================

X = data[
[
'Length',
'SpecialChars',
'Keyword',
'NumLinks',
'NumUppercaseWords',
'NumExclamations'
]
]

y = data['Spam']

# ==================================================
# STEP 4 : TRAIN TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==================================================
# STEP 5 : CREATE ADABOOST MODEL
# ==================================================

model = AdaBoostClassifier(
    n_estimators=100,
    learning_rate=1.0,
    random_state=42
)

# ==================================================
# STEP 6 : TRAIN MODEL
# ==================================================

model.fit(X_train, y_train)

print("\nModel Training Completed")

# ==================================================
# STEP 7 : PREDICTION
# ==================================================

y_pred = model.predict(X_test)

# ==================================================
# STEP 8 : EVALUATION
# ==================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print("Accuracy  :", round(accuracy*100,2), "%")
print("Precision :", round(precision*100,2), "%")
print("Recall    :", round(recall*100,2), "%")
print("F1 Score  :", round(f1*100,2), "%")

# ==================================================
# STEP 9 : CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()
plt.title("Confusion Matrix")
plt.show()

# ==================================================
# STEP 10 : CLASSIFICATION REPORT
# ==================================================

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred
    )
)

# ==================================================
# STEP 11 : FEATURE IMPORTANCE
# ==================================================

importance = model.feature_importances_

feature_names = X.columns

print("\nFEATURE IMPORTANCE")

for feature, score in zip(
        feature_names,
        importance):
    print(feature, ":", round(score,4))

# ==================================================
# STEP 12 : VISUALIZATION
# ==================================================

plt.figure(figsize=(8,5))

plt.bar(
    feature_names,
    importance
)

plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=20)

plt.show()

# ==================================================
# STEP 13 : MANUAL EMAIL PREDICTION
# ==================================================

print("\nENTER EMAIL DETAILS")

length = float(input("Length : "))
special = float(input("Special Characters : "))
keyword = float(input("Keyword Present (1/0) : "))
links = float(input("Number of Links : "))
upper = float(input("Uppercase Words : "))
exclaim = float(input("Exclamation Marks : "))

sample = [[
    length,
    special,
    keyword,
    links,
    upper,
    exclaim
]]

prediction = model.predict(sample)

print("\nRESULT")

if prediction[0] == 1:
    print("SPAM EMAIL")
else:
    print("NOT SPAM EMAIL")
