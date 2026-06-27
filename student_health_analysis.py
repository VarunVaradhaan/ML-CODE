"""
=============================================================
  STUDENT MENTAL HEALTH & BURNOUT — ML Analysis Pipeline
  Dataset: student_mental_health_burnout_1M.CSV (Kaggle)
  Target : risk_level  (Low / Medium / High)
=============================================================
  All output images saved in the SAME folder as this script.
  Works on Windows, macOS, and Linux.
"""

# ─── IMPORTS ─────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.feature_selection import SelectKBest, f_classif

# ── Output directory = same folder as this .py file ──────────────────────────
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

def out(filename):
    return os.path.join(OUT_DIR, filename)

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    USE_XGB = True
except ImportError:
    USE_XGB = False
    print("XGBoost not installed — using GradientBoostingClassifier instead.")

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f9f9f9",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "font.family": "DejaVu Sans",
})

# ─── 1. DATASET LOADING ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  1. LOADING DATASET")
print("=" * 60)

# Auto-find the CSV in the same folder
csv_files = (glob.glob(out("*.csv")) + glob.glob(out("*.CSV")))
csv_path  = next((f for f in csv_files if "student" in f.lower()), None)

if not csv_path:
    raise FileNotFoundError(
        "No student*.csv found in the script folder.\n"
        f"Folder checked: {OUT_DIR}"
    )

print(f"Reading: {os.path.basename(csv_path)}")

# 1M rows is large — sample 100 k for speed; use full set if you prefer
SAMPLE = 20_000
df = pd.read_csv(csv_path, low_memory=False)
print(f"Full dataset: {len(df):,} rows  x  {df.shape[1]} cols")

if len(df) > SAMPLE:
    df = df.sample(n=SAMPLE, random_state=42).reset_index(drop=True)
    print(f"Sampled      : {len(df):,} rows  (set SAMPLE = None to use all)")

print("\nFirst 5 rows:")
print(df.head())
print(f"\nTarget distribution (risk_level):\n{df['risk_level'].value_counts()}")

# ─── 2. DATA PREPROCESSING ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  2. DATA PREPROCESSING")
print("=" * 60)

# Drop rows where target is missing
df = df.dropna(subset=["risk_level"])

print(f"\nMissing values before imputation:")
print(df.isnull().sum()[df.isnull().sum() > 0].to_string() or "  None")

# Numeric columns — median imputation
num_cols = df.select_dtypes(include=np.number).columns.tolist()
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Categorical — mode imputation
cat_raw = ["gender"]
for col in cat_raw:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

print(f"Missing values after: {df.isnull().sum().sum()} total")

# Encode gender
le_gender = LabelEncoder()
df["gender_enc"] = le_gender.fit_transform(df["gender"].astype(str))

# Encode target
le_target = LabelEncoder()
df["target"] = le_target.fit_transform(df["risk_level"])
class_names = le_target.classes_.tolist()
print(f"\nTarget classes: {class_names}")

# ── Feature Engineering ───────────────────────────────────────────────────────
df["stress_anxiety"]       = df["stress_level"]   * df["anxiety_score"]
df["mental_wellness"]      = (
    df["mental_health_index"] * 0.4
    + (10 - df["stress_level"]) * 0.4
    + df["sleep_hours"]        * 0.3
)
df["pressure_support_gap"] = df["exam_pressure"] - df["social_support"]

print("\nEngineered features: stress_anxiety, mental_wellness, pressure_support_gap")

# ─── 3. EDA ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  3. EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

print("\nDescriptive Statistics:")
print(df[num_cols].describe().round(2).to_string())

palette = {"Low": "#4CAF50", "Medium": "#FF9800", "High": "#F44336"}
# fallback if class names differ
pal_default = ["#4CAF50", "#FF9800", "#F44336", "#9C27B0"]
c_map = {cls: pal_default[i % len(pal_default)] for i, cls in enumerate(class_names)}

# Figure 1: EDA Overview
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("EDA — Student Mental Health & Burnout", fontsize=16, fontweight="bold")

# (a) Risk level distribution
counts = df["risk_level"].value_counts()
axes[0, 0].bar(counts.index, counts.values,
               color=[c_map.get(c, "#2196F3") for c in counts.index], edgecolor="white")
axes[0, 0].set_title("Risk Level Distribution")
axes[0, 0].set_ylabel("Count")

# (b) Sleep hours by risk level
for label in class_names:
    grp = df[df["risk_level"] == label]["sleep_hours"]
    axes[0, 1].hist(grp, alpha=0.6, label=label, bins=20,
                    color=c_map.get(label, "#2196F3"))
axes[0, 1].set_title("Sleep Hours by Risk Level")
axes[0, 1].set_xlabel("Sleep Hours"); axes[0, 1].legend()

# (c) Stress level boxplot
df.boxplot(column="stress_level", by="risk_level", ax=axes[0, 2], grid=False,
           boxprops=dict(color="#2196F3"), medianprops=dict(color="#F44336"))
axes[0, 2].set_title("Stress Level by Risk Level")
plt.sca(axes[0, 2]); plt.xticks(rotation=15)

# (d) Burnout score distribution
axes[1, 0].hist(df["burnout_score"], bins=30, color="#9C27B0", edgecolor="white", alpha=0.8)
axes[1, 0].set_title("Burnout Score Distribution")
axes[1, 0].set_xlabel("Burnout Score")

# (e) Anxiety score by risk level
df.boxplot(column="anxiety_score", by="risk_level", ax=axes[1, 1], grid=False,
           boxprops=dict(color="#FF9800"), medianprops=dict(color="#2196F3"))
axes[1, 1].set_title("Anxiety Score by Risk Level")
plt.sca(axes[1, 1]); plt.xticks(rotation=15)

# (f) Gender distribution
g_counts = df["gender"].value_counts()
axes[1, 2].pie(g_counts, labels=g_counts.index, autopct="%1.1f%%",
               colors=["#42A5F5", "#EF5350", "#66BB6A", "#FFA726"])
axes[1, 2].set_title("Gender Distribution")

plt.tight_layout()
plt.savefig(out("eda_overview.png"), dpi=130, bbox_inches="tight")
plt.close()
print("Saved: eda_overview.png")

# Figure 2: Correlation Heatmap
fig, ax = plt.subplots(figsize=(13, 10))
heat_cols = ["age", "study_hours_per_day", "exam_pressure", "stress_level",
             "anxiety_score", "depression_score", "sleep_hours",
             "physical_activity", "social_support", "screen_time",
             "burnout_score", "mental_health_index", "dropout_risk", "target"]
heat_cols = [c for c in heat_cols if c in df.columns]
corr = df[heat_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn_r",
            center=0, ax=ax, linewidths=0.5, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 8})
ax.set_title("Correlation Heatmap — Numeric Features vs Target", fontsize=14, pad=12)
plt.tight_layout()
plt.savefig(out("correlation_heatmap.png"), dpi=130, bbox_inches="tight")
plt.close()
print("Saved: correlation_heatmap.png")

# ─── 4. FEATURE SELECTION ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  4. FEATURE SELECTION")
print("=" * 60)

# ── burnout_score, mental_health_index, dropout_risk are EXCLUDED ────────────
# They are composite scores derived from risk_level in this dataset, so
# including them causes ~100% accuracy (data leakage). We train only on
# the raw behavioural / demographic inputs a model would have in the real world.
feature_cols = [
    "age", "academic_year", "study_hours_per_day", "exam_pressure",
    "academic_performance", "stress_level", "anxiety_score", "depression_score",
    "sleep_hours", "physical_activity", "social_support", "screen_time",
    "internet_usage", "financial_stress", "family_expectation",
    "gender_enc",
    # engineered
    "stress_anxiety", "mental_wellness", "pressure_support_gap"
]
feature_cols = [c for c in feature_cols if c in df.columns]

X_all = df[feature_cols].fillna(0)
y     = df["target"]

selector = SelectKBest(score_func=f_classif, k="all")
selector.fit(X_all, y)
scores = pd.Series(selector.scores_, index=feature_cols).sort_values(ascending=False)
print("\nTop 12 features by ANOVA F-score:")
print(scores.head(12).round(2).to_string())

fig, ax = plt.subplots(figsize=(10, 7))
scores.head(15).sort_values().plot(kind="barh", ax=ax, color="#5C6BC0", edgecolor="white")
ax.set_title("Top 15 Features — ANOVA F-Score", fontsize=13)
ax.set_xlabel("F-Score")
plt.tight_layout()
plt.savefig(out("feature_importance.png"), dpi=130, bbox_inches="tight")
plt.close()
print("Saved: feature_importance.png")

top_features = scores.head(12).index.tolist()
X = df[top_features].fillna(0)

# ─── 5. TRAIN / TEST SPLIT & SCALING ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\nTrain: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")

# ─── 6. MODEL BUILDING ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  5. MODEL BUILDING")
print("=" * 60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=200, max_depth=10,
                                                    random_state=42),
}
if USE_XGB:
    models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                       use_label_encoder=False, eval_metric="mlogloss",
                                       random_state=42)
else:
    models["Gradient Boosting"] = GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                                               learning_rate=0.1, random_state=42)

results = {}
for name, model in models.items():
    Xtr = X_train_sc if name == "Logistic Regression" else X_train
    Xte = X_test_sc  if name == "Logistic Regression" else X_test

    print(f"\nTraining {name}...")
    model.fit(Xtr, y_train)
    preds  = model.predict(Xte)
    probas = model.predict_proba(Xte)

    acc  = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec  = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1   = f1_score(y_test, preds, average="weighted", zero_division=0)
    n_cls = len(class_names)
    auc  = roc_auc_score(y_test, probas, multi_class="ovr", average="weighted") if n_cls > 2 else roc_auc_score(y_test, probas[:, 1])

    results[name] = {
        "Accuracy": round(acc, 4), "Precision": round(prec, 4),
        "Recall":   round(rec, 4), "F1-Score":  round(f1, 4),
        "ROC-AUC":  round(auc, 4), "preds": preds,
        "probas": probas,           "model": model,
    }
    print(f"  Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}  AUC={auc:.4f}")
    print(classification_report(y_test, preds, target_names=class_names))

# ─── 7. CROSS VALIDATION ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  6. CROSS VALIDATION (StratifiedKFold, k=5)")
print("=" * 60)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}
for name, model in models.items():
    Xdata = X_train_sc if name == "Logistic Regression" else X_train.values
    print(f"CV: {name}...")
    scores_cv = cross_val_score(model, Xdata, y_train,
                                cv=cv, scoring="f1_weighted", n_jobs=1)
    cv_results[name] = scores_cv
    results[name]["CV_F1_mean"] = round(scores_cv.mean(), 4)
    results[name]["CV_F1_std"]  = round(scores_cv.std(),  4)
    print(f"  F1 = {scores_cv.mean():.4f} ± {scores_cv.std():.4f}  |  Folds: {np.round(scores_cv, 4)}")

# ─── 8. RESULT COMPARISON TABLE ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  7. RESULT COMPARISON TABLE")
print("=" * 60)

cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "CV_F1_mean", "CV_F1_std"]
comparison = pd.DataFrame(
    {name: {c: results[name][c] for c in cols} for name in models}
).T
print(comparison.to_string())

# ─── 9. VISUALIZATIONS ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  8. VISUALIZATIONS")
print("=" * 60)

n_models = len(models)
bar_pal   = ["#2196F3", "#4CAF50", "#FF9800"]

# Figure 3: Confusion Matrices
fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
if n_models == 1: axes = [axes]
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["preds"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5)
    ax.set_title(f"Confusion Matrix\n{name}", fontsize=11)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(out("confusion_matrices.png"), dpi=130, bbox_inches="tight")
plt.close()
print("Saved: confusion_matrices.png")

# Figure 4: Model Comparison Bar
fig, ax = plt.subplots(figsize=(10, 5))
metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
x = np.arange(len(metrics)); width = 0.8 / n_models
for i, (name, res) in enumerate(results.items()):
    ax.bar(x + i * width, [res[m] for m in metrics], width,
           label=name, color=bar_pal[i], edgecolor="white", alpha=0.9)
ax.set_xticks(x + width * (n_models - 1) / 2)
ax.set_xticklabels(metrics); ax.set_ylim(0, 1.15)
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
ax.legend(loc="lower right")
for rect in ax.patches:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2., h + 0.01,
            f"{h:.2f}", ha="center", va="bottom", fontsize=7)
plt.tight_layout()
plt.savefig(out("model_comparison.png"), dpi=130, bbox_inches="tight")
plt.close()
print("Saved: model_comparison.png")

# Figure 5: ROC Curves
fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
if n_models == 1: axes = [axes]
roc_colors = ["#4CAF50", "#FF9800", "#F44336", "#9C27B0"]
y_bin = pd.get_dummies(y_test).values
for ax, (name, res) in zip(axes, results.items()):
    for j, cls in enumerate(class_names):
        if j >= y_bin.shape[1]: break
        fpr, tpr, _ = roc_curve(y_bin[:, j], res["probas"][:, j])
        auc_val = roc_auc_score(y_bin[:, j], res["probas"][:, j])
        ax.plot(fpr, tpr, color=roc_colors[j % len(roc_colors)], lw=2,
                label=f"{cls} (AUC={auc_val:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title(f"ROC Curve — {name}", fontsize=11)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8)
plt.suptitle("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(out("roc_curves.png"), dpi=130, bbox_inches="tight")
plt.close()
print("Saved: roc_curves.png")

# Figure 6: Cross-Validation per Fold
fig, ax = plt.subplots(figsize=(8, 5))
for i, (name, cv_sc) in enumerate(cv_results.items()):
    ax.plot(range(1, 6), cv_sc, marker="o", lw=2, label=name, color=bar_pal[i])
    ax.axhline(cv_sc.mean(), linestyle="--", color=bar_pal[i], alpha=0.5)
ax.set_xticks(range(1, 6)); ax.set_xlabel("Fold")
ax.set_ylabel("F1-Score (Weighted)")
ax.set_title("Cross-Validation F1-Scores per Fold", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(out("cross_validation.png"), dpi=130, bbox_inches="tight")
plt.close()
print("Saved: cross_validation.png")

# Figure 7: RF Feature Importances
rf_model = results["Random Forest"]["model"]
fi = pd.Series(rf_model.feature_importances_, index=top_features).sort_values()
fig, ax = plt.subplots(figsize=(10, 6))
fi.plot(kind="barh", ax=ax, color="#66BB6A", edgecolor="white")
ax.set_title("Random Forest — Feature Importances", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig(out("rf_feature_importance.png"), dpi=130, bbox_inches="tight")
plt.close()
print("Saved: rf_feature_importance.png")

# Figure 8: Pairplot (sample 3000 for speed)
print("\nGenerating pairplot (may take a moment)...")
pair_cols = ["sleep_hours", "stress_level", "burnout_score", "anxiety_score", "risk_level"]
pair_df   = df[pair_cols].sample(n=min(3000, len(df)), random_state=42)
g = sns.pairplot(pair_df, hue="risk_level", palette=c_map, diag_kind="kde",
                 plot_kws={"alpha": 0.5, "s": 15})
g.figure.suptitle("Pairplot — Key Mental Health Features", y=1.01, fontsize=13)
g.figure.savefig(out("pairplot.png"), dpi=110, bbox_inches="tight")
plt.close()
print("Saved: pairplot.png")

# ─── FINAL SUMMARY ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  RESULT COMPARISON TABLE (FINAL)")
print("=" * 60)
print(comparison.to_string())
best = comparison["F1-Score"].idxmax()
print(f"\nBest model by F1-Score : {best}  ({comparison.loc[best, 'F1-Score']:.4f})")
print(f"All plots saved to     : {OUT_DIR}")
print("Done.")
