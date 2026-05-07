import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, KBinsDiscretizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------
# 1. Load Data & Setup
# ---------------------------------------------------------
df = pd.read_csv("mobile_price.csv")
X = df.drop(columns=['price_range'])
y = df['price_range'].values

n_clusters = 4
seeds = [0, 10, 42, 100, 999]

def get_metrics(y_true, y_pred):
    cost_matrix = np.zeros((n_clusters, n_clusters))
    for i in range(n_clusters):
        for j in range(n_clusters):
            cost_matrix[i, j] = -np.sum((y_pred == i) & (y_true == j))
            
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    mapping = {row_ind[i]: col_ind[i] for i in range(len(row_ind))}
    y_pred_mapped = np.array([mapping[val] for val in y_pred])
    
    return [accuracy_score(y_true, y_pred_mapped),
            precision_score(y_true, y_pred_mapped, average='macro', zero_division=0),
            recall_score(y_true, y_pred_mapped, average='macro', zero_division=0),
            f1_score(y_true, y_pred_mapped, average='macro', zero_division=0)]

# ---------------------------------------------------------
# 2. Baseline K-Means
# ---------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

baseline_metrics = []
for s in seeds:
    kmeans_base = KMeans(n_clusters=n_clusters, random_state=s, n_init=10)
    baseline_metrics.append(get_metrics(y, kmeans_base.fit_predict(X_scaled)))
base_avg = np.mean(baseline_metrics, axis=0)

# ---------------------------------------------------------
# 3. CAR-Weighted K-Means Prep
# ---------------------------------------------------------
# Discretize for rule mining
kbd = KBinsDiscretizer(n_bins=4, encode='ordinal', strategy='quantile')
X_binned = kbd.fit_transform(X)

# Calculate Base Confidences
feature_weights = np.zeros(X.shape[1])
for f_idx in range(X.shape[1]):
    max_conf = 0
    for bin_val in range(4):
        mask = (X_binned[:, f_idx] == bin_val)
        if np.sum(mask) == 0: continue
        class_counts = np.bincount(y[mask], minlength=4)
        confidences = class_counts / np.sum(mask)
        max_conf = max(max_conf, np.max(confidences))
    feature_weights[f_idx] = max_conf

results = {"Baseline": base_avg}

# ---------------------------------------------------------
# 4. Loop over Boosted Weight Exponents (Power 1, 2, 3)
# ---------------------------------------------------------
powers_to_test = [1, 2, 3]

for power in powers_to_test:

    boosted_weights = feature_weights ** power
    
    X_weighted = X_scaled * boosted_weights
    
    power_metrics = []
    for s in seeds:
        kmeans_prop = KMeans(n_clusters=n_clusters, random_state=s, n_init=10)
        power_metrics.append(get_metrics(y, kmeans_prop.fit_predict(X_weighted)))
    
    # Store the averaged results for this power level
    results[f"Power={power}"] = np.mean(power_metrics, axis=0)

# ---------------------------------------------------------
# 5. Output
# ---------------------------------------------------------
print("=== Feature Weights Evolution ===")
print(f"{'Feature':<15} | {'Base Conf':<10} | {'Power=2':<10} | {'Power=3':<10}")
print("-" * 55)
for col, w in zip(X.columns, feature_weights):
    print(f"{col:<15} | {w:<10.3f} | {w**2:<10.3f} | {w**3:<10.3f}")

print("\n=== Performance Comparison (Averaged over seeds) ===")
print(f"{'Metric':<12} | {'Baseline':<12} | {'CAR (Pow=1)':<12} | {'CAR (Pow=2)':<12} | {'CAR (Pow=3)':<12}")
print("-" * 75)
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
for i, name in enumerate(metrics_names):
    print(f"{name:<12} | {results['Baseline'][i]:<12.4f} | {results['Power=1'][i]:<12.4f} | {results['Power=2'][i]:<12.4f} | {results['Power=3'][i]:<12.4f}")