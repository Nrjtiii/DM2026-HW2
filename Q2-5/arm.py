import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

# ---------------------------------------------------------
# 1. Load and Preprocess the Dataset
# ---------------------------------------------------------
# Load the dataset (Make sure 'mobile_price.csv' is in the same directory)
df = pd.read_csv('mobile_price.csv')

# Filter the dataset: select only samples where "price_range" = 1
df_filtered = df[df['price_range'] == 1]

# Focus on the four specific feature columns
features = ['ram', 'int_memory', 'px_width', 'battery_power']
df_selected = df_filtered[features]

# ---------------------------------------------------------
# 2. Categorize Features (low, medium, high using 3:4:3 ratio)
# ---------------------------------------------------------
# Calculate min, max, and boundaries for each feature
boundaries = {}
for col in features:
    col_min = df_selected[col].min()
    col_max = df_selected[col].max()
    col_range = col_max - col_min
    
    boundaries[col] = {
        'low_bound': col_min + (0.3 * col_range),
        'med_bound': col_min + (0.7 * col_range)
    }

# Convert each row into a transaction list
transactions = []
for index, row in df_selected.iterrows():
    transaction = []
    for col in features:
        val = row[col]
        bounds = boundaries[col]
        
        # Apply the 3:4:3 categorization
        if val <= bounds['low_bound']:
            category = 'low'
        elif val <= bounds['med_bound']:
            category = 'medium'
        else:
            category = 'high'
            
        transaction.append(f"{col}_{category}")
    transactions.append(transaction)

# Convert the transactions format into a one-hot encoded boolean DataFrame
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df_trans = pd.DataFrame(te_ary, columns=te.columns_)

# ---------------------------------------------------------
# 3(a). Frequent Patterns using FP-Growth
# ---------------------------------------------------------
# List all frequent patterns showing support >= 0.3
frequent_patterns = fpgrowth(df_trans, min_support=0.3, use_colnames=True)

print("=== Question 3(a): Frequent Patterns (support >= 0.3) ===")
print(frequent_patterns.sort_values(by='support', ascending=False).to_string(index=False))
print("\n" + "="*70 + "\n")

# ---------------------------------------------------------
# 3(b). Association Rules
# ---------------------------------------------------------
# Generate association rules from the frequent itemsets
# First filter by confidence >= 0.4
rules = association_rules(frequent_patterns, metric="confidence", min_threshold=0.4)

# Then filter by lift >= 0.8
# (Support >= 0.3 is already satisfied since they are generated from frequent_patterns)
rules_filtered = rules[rules['lift'] >= 0.8]

print("=== Question 3(b): Association Rules (support >= 0.3, confidence >= 0.4, lift >= 0.8) ===")
# Selecting columns to display cleanly
display_columns = ['antecedents', 'consequents', 'support', 'confidence', 'lift']
print(rules_filtered[display_columns].sort_values(by='lift', ascending=False).to_string(index=False))
print("\n" + "="*70 + "\n")

# ---------------------------------------------------------
# 3(c). Observations Placeholder
# ---------------------------------------------------------
print("=== Question 3(c): Observations ===")
print("Based on the outputs above, describe the relationships found.")
print("(e.g., 'Phones in price_range=1 frequently have low RAM alongside medium battery power...')")