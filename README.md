# 🧠 Machine Learning Lab Programs & Case Study

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557c)
![License](https://img.shields.io/badge/License-MIT-green)

> A complete collection of Machine Learning algorithms implemented from scratch and using Python ML libraries — covering supervised learning, unsupervised learning, neural networks, and a full end-to-end case study on **Student Mental Health & Burnout** using a 1-million-record Kaggle dataset.

---

## 📁 Repository Structure

```
ML-Lab/
│
├── Part_A/
│   ├── 01_Candidate_Elimination/
│   │   ├── candidate_elimination.py
│   │   └── training_data.csv
│   ├── 02_ID3_Decision_Tree/
│   │   ├── id3_decision_tree.py
│   │   └── dataset.csv
│   ├── 03_Backpropagation_ANN/
│   │   └── backpropagation_ann.py
│   ├── 04_Naive_Bayes/
│   │   ├── naive_bayes.py
│   │   └── training_data.csv
│   ├── 05_KNN_Iris/
│   │   └── knn_iris.py
│   ├── 06_EM_KMeans_Clustering/
│   │   ├── em_kmeans_clustering.py
│   │   └── data.csv
│   ├── 07_Locally_Weighted_Regression/
│   │   └── lwr.py
│   ├── 08_SVM_Classification/
│   │   └── svm_classification.py
│   └── 09_Random_Forest/
│       └── random_forest.py
│
├── Part_B/
│   ├── 01_Linear_Regression_Weather/
│   │   ├── linear_regression_weather.py
│   │   └── weather_dataset.csv
│   ├── 02_AdaBoost_Spam/
│   │   └── adaboost_spam.py
│   └── 03_Gradient_Descent/
│       └── gradient_descent.py
│
├── Case_Study/
│   ├── student_health_analysis.py
│   ├── student_health_final_report.docx
│   ├── student_mental_health_burnout_1M.csv         ← (download from Kaggle)
│   ├── student_mental_health_burnout_1M_CHANGED.csv ← (modified version)
│   └── plots/
│       ├── eda_v1.png
│       ├── eda_v2.png
│       ├── eda_v3.png
│       ├── corr_v1.png  ...
│       └── comparison_bar.png
│
├── requirements.txt
└── README.md
```

---

## 🗂️ Part A — Core ML Algorithms

### 1. 🔍 Candidate Elimination Algorithm
> Outputs all hypotheses consistent with a given training dataset (stored in CSV).

- Implements the **version space** concept with S (most specific) and G (most general) boundary sets
- Reads training examples from `.csv`
- Prints the final consistent hypothesis set

```bash
python Part_A/01_Candidate_Elimination/candidate_elimination.py
```

---

### 2. 🌳 ID3 Decision Tree
> Builds a decision tree using **Information Gain** and classifies new samples.

- Implements ID3 from scratch using entropy and information gain
- Visualises the resulting tree
- Classifies user-provided test samples

```bash
python Part_A/02_ID3_Decision_Tree/id3_decision_tree.py
```

---

### 3. 🧬 Backpropagation — Artificial Neural Network
> Trains a multi-layer ANN using the **Backpropagation** algorithm.

- Custom implementation of forward pass and backward pass
- Sigmoid activation with adjustable learning rate and epochs
- Evaluated on classification and regression datasets

```bash
python Part_A/03_Backpropagation_ANN/backpropagation_ann.py
```

---

### 4. 📊 Naïve Bayesian Classifier
> Implements Naïve Bayes from a CSV training file and computes accuracy on test sets.

- Reads training data from `.csv`
- Calculates prior and likelihood probabilities
- Prints accuracy on multiple test datasets

```bash
python Part_A/04_Naive_Bayes/naive_bayes.py
```

---

### 5. 🌸 K-Nearest Neighbor — Iris Dataset
> Classifies the Iris dataset using KNN. Prints both correct and wrong predictions.

- Uses `sklearn.neighbors.KNeighborsClassifier`
- Prints classification report with correct vs incorrect labels
- Configurable `k` value

```bash
python Part_A/05_KNN_Iris/knn_iris.py
```

**Sample Output:**
```
✅ Correct: Actual=setosa     Predicted=setosa
❌ Wrong  : Actual=versicolor  Predicted=virginica
Accuracy: 96.67%
```

---

### 6. 🔵 EM Algorithm vs K-Means Clustering
> Applies both **EM (Gaussian Mixture Model)** and **K-Means** on the same CSV dataset and compares results.

- Side-by-side cluster visualisation
- Silhouette score comparison
- Commentary on cluster quality

```bash
python Part_A/06_EM_KMeans_Clustering/em_kmeans_clustering.py
```

---

### 7. 📈 Locally Weighted Regression (LWR)
> Non-parametric regression that fits local models for each query point.

- Implements the Gaussian kernel weight function
- Draws prediction curve vs actual data points using `matplotlib`
- Configurable bandwidth parameter `τ`

```bash
python Part_A/07_Locally_Weighted_Regression/lwr.py
```

---

### 8. 🔷 Support Vector Machine (SVM)
> SVM classifier for binary and multi-class problems.

- Uses `sklearn.svm.SVC` with RBF and linear kernels
- Plots decision boundary
- Prints classification report and confusion matrix

```bash
python Part_A/08_SVM_Classification/svm_classification.py
```

---

### 9. 🌲 Random Forest
> Random Forest classifier with result matrix, evaluation metrics, and accuracy.

- `n_estimators`, `max_depth` configurable
- Outputs: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- Feature importance bar chart

```bash
python Part_A/09_Random_Forest/random_forest.py
```

---

## 🗂️ Part B — Applied ML

### B1. 🌦️ Linear Regression — Weather Dataset
> Predicts temperature or rainfall from a historical weather dataset.

- Implements simple and multiple linear regression
- Evaluation: MAE, MSE, RMSE, R² Score
- Plots actual vs predicted values

```bash
python Part_B/01_Linear_Regression_Weather/linear_regression_weather.py
```

---

### B2. 📧 AdaBoost — Spam Classifier
> Predicts whether an email is Spam or Not Spam using AdaBoost.

- Features: message length, special character count, keyword presence
- `AdaBoostClassifier` with `DecisionTreeClassifier` base learner
- Prints accuracy and classification report

```bash
python Part_B/02_AdaBoost_Spam/adaboost_spam.py
```

---

### B3. 📉 Gradient Descent Visualisation
> Implements gradient descent to find a local minimum and visualises convergence using `matplotlib`.

- Plots the loss curve over iterations
- Plots the cost function surface (2D and 3D)
- Configurable learning rate and initial point

```bash
python Part_B/03_Gradient_Descent/gradient_descent.py
```

---

## 🏥 Case Study — Student Mental Health & Burnout

### 📌 Title
**Predicting Student Mental Health Risk Level Using Machine Learning: A Comparative Analysis Across Three Dataset Versions**

### 📂 Dataset
| File | Rows | Columns | Source |
|------|------|---------|--------|
| `student_mental_health_burnout_1M.csv` | 1,000,000 | 20 | [Kaggle](https://www.kaggle.com/datasets/ayeshasiddiqa123/student-health) |
| `student_mental_health_burnout_1M_CHANGED.csv` | 1,000,000 | 19 | Modified version |

> **Note:** Download the CSV from Kaggle and place it in the `Case_Study/` folder before running.

### 🔄 Three Dataset Versions Compared

| Version | Change | Columns | Target Classes |
|---------|--------|---------|----------------|
| **V1** Original | None | 20 | Low / Medium / High |
| **V2** Changed | `depression_score` deleted, columns reordered | 19 | Low / Medium / High |
| **V3** Low→High | All `Low` values in `risk_level` changed to `High` | 19 | Medium / High |

### 🤖 Models Trained
- Logistic Regression
- Random Forest (100 estimators)
- Gradient Boosting (100 estimators)

### 📊 Results Summary

| Dataset | Model | Accuracy | F1-Score | ROC-AUC |
|---------|-------|----------|----------|---------|
| V1 Original | Logistic Regression | **0.8738** | **0.8691** | **0.9361** |
| V1 Original | Random Forest | 0.8708 | 0.8650 | 0.9324 |
| V1 Original | Gradient Boosting | 0.8680 | 0.8640 | 0.9312 |
| V2 Changed | Logistic Regression | 0.8730 | 0.8683 | 0.9358 |
| V2 Changed | Random Forest | 0.8678 | 0.8619 | 0.9318 |
| V2 Changed | Gradient Boosting | 0.8670 | 0.8626 | 0.9321 |
| V3 Low→High | Logistic Regression | 0.8658 | 0.8616 | 0.9133 |
| V3 Low→High | Random Forest | 0.8618 | 0.8597 | 0.9160 |
| V3 Low→High | **Gradient Boosting** | 0.8638 | **0.8633** | 0.9186 |

### ▶️ How to Run

```bash
# 1. Place the CSV in Case_Study/ folder
# 2. Run the analysis
python Case_Study/student_health_analysis.py
```

All 18 output plots are saved automatically in the same folder as the script.

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/ML-Lab.git
cd ML-Lab

# Install dependencies
pip install -r requirements.txt
```

### `requirements.txt`
```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.8+ | Core language |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| Matplotlib / Seaborn | Visualisation |
| scikit-learn | ML models and metrics |

---

## 📌 Key Concepts Covered

- ✅ Supervised Learning — Classification & Regression
- ✅ Unsupervised Learning — Clustering (K-Means, EM/GMM)
- ✅ Neural Networks — Backpropagation from scratch
- ✅ Ensemble Methods — Random Forest, AdaBoost, Gradient Boosting
- ✅ Instance-Based Learning — KNN, Locally Weighted Regression
- ✅ Kernel Methods — SVM
- ✅ Probabilistic Models — Naïve Bayes
- ✅ Hypothesis Space Search — Candidate Elimination, ID3
- ✅ Optimization — Gradient Descent
- ✅ End-to-End Case Study — EDA, Feature Engineering, CV, Comparison

---

## 👤 Author

**Saviv** — Engineering Student, 6th Semester  
📧 your.email@example.com  
🔗 [LinkedIn](https://linkedin.com/in/yourprofile)

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute with attribution.

---

> ⭐ *If this repository helped you, please give it a star!*
