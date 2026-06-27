import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
# Step 1: Load dataset
data = pd.read_csv('wineing.csv')
# Step 2: Select numeric columns
X = data.select_dtypes(include=['float64','int64'])
# Step 3: Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# -----------------------------
# 🔹 Find Best K using Silhouette Score
# -----------------------------
print("Finding best K...\n")
best_k = 2
best_score = -1
for k in range(2, 8):
    kmeans = KMeans(n_clusters=k, random_state=0)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"K = {k}, Silhouette Score = {round(score,3)}")
    if score > best_score:
        best_score = score
        best_k = k
print("\nBest K:", best_k)
# -----------------------------
# Step 4: Apply K-Means with best K
# -----------------------------
kmeans = KMeans(n_clusters=best_k, random_state=0)
k_labels = kmeans.fit_predict(X_scaled)
centers = kmeans.cluster_centers_
# -----------------------------
# Step 5: Apply EM (GMM) with same K
# -----------------------------
gmm = GaussianMixture(n_components=best_k, random_state=0)
g_labels = gmm.fit_predict(X_scaled)
g_centers = gmm.means_
# -----------------------------
# 🔹 Comparison Metrics
# -----------------------------
k_sil = silhouette_score(X_scaled, k_labels)
g_sil = silhouette_score(X_scaled, g_labels)
print("\nFinal Comparison:")
print("K-Means Silhouette Score:", round(k_sil, 3))
print("GMM Silhouette Score:", round(g_sil, 3))
# -----------------------------
# Step 6: Visualization (2D using first 2 features)
# -----------------------------
plt.figure()
# K-Means Plot
plt.subplot(1,2,1)
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=k_labels)
plt.title(f"K-Means (K={best_k})")
# GMM Plot
plt.subplot(1,2,2)
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=g_labels)
plt.title(f"GMM (K={best_k})")
plt.show()
