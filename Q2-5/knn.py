import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.cluster import adjusted_rand_score

# ==========================================
# 4(a). Data Splitting and Standardization
# ==========================================


# Load the dataset
df = pd.read_csv("mobile_price.csv")

# Split into features (X) and labels (y)
X = df.drop("price_range", axis=1)
y = df["price_range"]

# Standardize the features using z-score standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 4(b). PCA Projection and Visualization
# ==========================================
# Project features onto 2 dimensions using PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Visualize the scatterplot for the first two principal components
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette="viridis", legend="full")
plt.title("4(b): PCA - First Two Principal Components (True Labels)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Class Labels")
plt.show()

# ==========================================
# 4(c). K-Means Clustering using ALL Features
# ==========================================
# Apply K-means to cluster data into 4 clusters using the standardized original features
kmeans_all = KMeans(n_clusters=4, random_state=42)
clusters_all = kmeans_all.fit_predict(X_scaled)

# Report clustering performance using adjusted_rand_score
ari_all = adjusted_rand_score(y, clusters_all)
print(f"4(c) Clustering Performance (All Features) - Adjusted Rand Score: {ari_all:.4f}")

# Visualize the clustering results
# Note: We plot the 2D PCA coordinates but color them by the clusters formed from ALL features
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters_all, palette="Set1", legend="full")
plt.title("4(c): K-Means Clusters (Trained on All Features)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Cluster ID")
plt.show()

# ==========================================
# 4(d). K-Means Clustering using 2D PCA Features
# ==========================================
# Apply K-means to cluster data into 4 clusters using ONLY the 2D PCA features
kmeans_pca = KMeans(n_clusters=4, random_state=42)
clusters_pca = kmeans_pca.fit_predict(X_pca)

# Report clustering performance using adjusted_rand_score
ari_pca = adjusted_rand_score(y, clusters_pca)
print(f"4(d) Clustering Performance (PCA Features) - Adjusted Rand Score: {ari_pca:.4f}")

# Visualize the clustering results
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters_pca, palette="Set1", legend="full")
plt.title("4(d): K-Means Clusters (Trained on 2D PCA Features)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Cluster ID")
plt.show()
