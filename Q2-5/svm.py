import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

# Load data
df = pd.read_csv('mobile_price.csv')
X = df.drop('price_range', axis=1)
y = df['price_range']

# Split: 60% Train, 20% Val, 20% Test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Define a range of C values spanning multiple magnitudes
c_values = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]

# c_values = [1]

# List to store metrics as dictionaries for easy tabular conversion
results = []

print("Training SVM models across different C values...")

# Loop through the C values, train, and evaluate
for c in c_values:
    # Train SVM
    clf = SVC(C=c).fit(X_train, y_train)
    
    # Calculate predictions
    train_preds = clf.predict(X_train)
    val_preds = clf.predict(X_val)
    test_preds = clf.predict(X_test)
    
    # Calculate metrics
    train_acc = accuracy_score(y_train, train_preds)
    val_acc = accuracy_score(y_val, val_preds)
    test_acc = accuracy_score(y_test, test_preds)
    
    train_f1 = f1_score(y_train, train_preds, average='weighted')
    val_f1 = f1_score(y_val, val_preds, average='weighted')
    test_f1 = f1_score(y_test, test_preds, average='weighted')
    
    # Store in our results list
    results.append({
        'C': c,
        'Train Acc': train_acc,
        'Val Acc': val_acc,
        'Test Acc': test_acc,
        'Train F1': train_f1,
        'Val F1': val_f1,
        'Test F1': test_f1
    })

# Create a DataFrame for the table display
results_df = pd.DataFrame(results)

# ----------------- Tabular Output -----------------
print("\n--- Performance Summary based on C Parameter ---")
# Using pandas to print a nicely formatted table
print(results_df.to_string(index=False))


# ----------------- Visualization -----------------
# Create a figure with 2 subplots (1 row, 2 columns)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Subplot 1: Accuracy
axes[0].plot(results_df['C'], results_df['Train Acc'], marker='o', label='Training')
axes[0].plot(results_df['C'], results_df['Val Acc'], marker='s', label='Validation')
axes[0].plot(results_df['C'], results_df['Test Acc'], marker='^', label='Testing')
axes[0].set_xscale('log')
axes[0].set_xlabel('C Parameter Value (Log Scale)', fontsize=12)
axes[0].set_ylabel('Accuracy Score', fontsize=12)
axes[0].set_title('Effect of C Parameter on Accuracy', fontsize=14)
axes[0].legend()
axes[0].grid(True, which="both", ls="--", alpha=0.5)

# Subplot 2: F1-Score
axes[1].plot(results_df['C'], results_df['Train F1'], marker='o', label='Training')
axes[1].plot(results_df['C'], results_df['Val F1'], marker='s', label='Validation')
axes[1].plot(results_df['C'], results_df['Test F1'], marker='^', label='Testing')
axes[1].set_xscale('log')
axes[1].set_xlabel('C Parameter Value (Log Scale)', fontsize=12)
axes[1].set_ylabel('F1 Score (Weighted)', fontsize=12)
axes[1].set_title('Effect of C Parameter on F1-Score', fontsize=14)
axes[1].legend()
axes[1].grid(True, which="both", ls="--", alpha=0.5)

# Adjust layout and display
plt.tight_layout()
plt.show()