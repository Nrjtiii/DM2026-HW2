import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.datasets import make_classification
from model.linear_model import LinearModel


# 1. Define Helper Functions for Classification
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -250, 250)))

def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def bce_gradient(y_true, y_pred):
    # Gradient of BCE with Sigmoid activation is (y_pred - y_true) / m
    # The fit method in your class does: grad_w = X.T @ grad
    return (y_pred - y_true) / len(y_true)

# 2. Setup Synthetic Data
X, y = make_classification(n_samples=500, n_features=10, random_state=42)
dim = X.shape[1]

# 3. Define Hyperparameter Search Space
learning_rates = [0.005, 0.01, 0.1, 0.5]
reg_lambdas = [1.0, 2.0, 4.0, 8.0]

# 4. Initialize KFold as requested
kf = KFold(n_splits=5, shuffle=True, random_state=40)

# 5. Perform Cross-Validation
results_matrix = []

print("Starting Cross-Validation...")

for lr in learning_rates:
    row_results = []
    for lamb in reg_lambdas:
        # Initialize model with current hyperparams
        # Note: verbose and plot_curve are False to avoid cluttering the output
        model = LinearModel(
            dim=dim,
            is_reg=False,
            loss_fn=binary_cross_entropy,
            grad_fn=bce_gradient,
            act_fn=sigmoid,
            lr=lr,
            reg_type='l2',
            reg_lambda=lamb,
            n_iteration=1000, # Increased iterations for convergence
            verbose=False,
            plot_curve=False
        )
        
        # Compute 5-fold CV accuracy
        scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')
        avg_accuracy = np.mean(scores)
        row_results.append(avg_accuracy)
        
    results_matrix.append(row_results)

# 6. Present Results in a 4x4 Table
df_results = pd.DataFrame(
    results_matrix, 
    index=[f"LR: {lr}" for lr in learning_rates], 
    columns=[f"Lambda: {l}" for l in reg_lambdas]
)

print("\nAverage Accuracy over 5-Fold Cross-Validation:")
print(df_results)