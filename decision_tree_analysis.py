import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# -------------------------------------------------
# 1 LOAD DATASET
# -------------------------------------------------

DATA_DIR = Path(r"c:\Users\Vishal\Downloads\statlog+german+credit+data (1)")
file_path = DATA_DIR / "villy" / "german_credit_data_encoded.csv"

df = pd.read_csv(file_path, index_col=0)

print("="*80)
print("DECISION TREE: MAX DEPTH ANALYSIS (2 to 20)")
print("="*80)
print(f"\nDataset Shape: {df.shape}")

# Prepare target variable
df["target"] = df["Risk_bad"].astype(int)

print("\nTarget Distribution:")
print(df["target"].value_counts())

# Drop target-related columns for features
X = df.drop(["target", "Risk_bad", "Risk_good"], axis=1)
y = df["target"]

print(f"\nNumber of Features: {X.shape[1]}")

# -------------------------------------------------
# 2 DEFINE 5-FOLD CROSS VALIDATION
# -------------------------------------------------

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# -------------------------------------------------
# 3 TEST DECISION TREES WITH DIFFERENT MAX DEPTHS
# -------------------------------------------------

depths = range(2, 21)
accuracy_scores = []
roc_auc_scores = []
accuracy_std = []
roc_auc_std = []

print("\n" + "="*80)
print("EVALUATING DECISION TREES AT DIFFERENT DEPTHS")
print("="*80)

for depth in depths:
    # Train Decision Tree with current max_depth
    dt_model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42,
        min_samples_split=20,
        min_samples_leaf=10
    )
    
    # Calculate accuracy
    acc_cv = cross_val_score(dt_model, X, y, cv=cv, scoring='accuracy')
    accuracy_scores.append(acc_cv.mean())
    accuracy_std.append(acc_cv.std())
    
    # Calculate ROC-AUC
    roc_cv = cross_val_score(dt_model, X, y, cv=cv, scoring='roc_auc')
    roc_auc_scores.append(roc_cv.mean())
    roc_auc_std.append(roc_cv.std())
    
    print(f"Depth {depth:2d}: Accuracy = {acc_cv.mean():.4f} (+/- {acc_cv.std():.4f}) | ROC-AUC = {roc_cv.mean():.4f} (+/- {roc_cv.std():.4f})")

# -------------------------------------------------
# 4 FIND BEST DEPTHS
# -------------------------------------------------

best_acc_idx = np.argmax(accuracy_scores)
best_roc_idx = np.argmax(roc_auc_scores)

best_acc_depth = list(depths)[best_acc_idx]
best_acc_score = accuracy_scores[best_acc_idx]

best_roc_depth = list(depths)[best_roc_idx]
best_roc_score = roc_auc_scores[best_roc_idx]

print("\n" + "="*80)
print("BEST DEPTHS FOUND")
print("="*80)
print(f"\nBest Accuracy:")
print(f"  Max Depth: {best_acc_depth}")
print(f"  Accuracy:  {best_acc_score:.4f} (+/- {accuracy_std[best_acc_idx]:.4f})")

print(f"\nBest ROC-AUC:")
print(f"  Max Depth: {best_roc_depth}")
print(f"  ROC-AUC:   {best_roc_score:.4f} (+/- {roc_auc_std[best_roc_idx]:.4f})")

# -------------------------------------------------
# 5 CREATE PLOTS (Similar to the reference image)
# -------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: ROC-AUC vs Max Depth
ax1 = axes[0]
ax1.plot(list(depths), roc_auc_scores, marker='o', linewidth=2, markersize=8, color='blue')
ax1.axhline(y=best_roc_score, color='red', linestyle='--', linewidth=2, 
            label=f'Best ROC-AUC')
ax1.scatter([best_roc_depth], [best_roc_score], color='red', s=200, zorder=5, marker='*')

ax1.set_xlabel('Max Depth', fontsize=12, fontweight='bold')
ax1.set_ylabel('ROC-AUC Score', fontsize=12, fontweight='bold')
ax1.set_title('Decision Tree: ROC-AUC vs Max Depth', fontsize=14, fontweight='bold')
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(range(2, 21, 2))

# Plot 2: Accuracy vs Max Depth
ax2 = axes[1]
ax2.plot(list(depths), accuracy_scores, marker='s', linewidth=2, markersize=8, color='green')
ax2.axhline(y=best_acc_score, color='red', linestyle='--', linewidth=2, 
            label=f'Best Accuracy')
ax2.scatter([best_acc_depth], [best_acc_score], color='red', s=200, zorder=5, marker='*')

ax2.set_xlabel('Max Depth', fontsize=12, fontweight='bold')
ax2.set_ylabel('Accuracy Score', fontsize=12, fontweight='bold')
ax2.set_title('Decision Tree: Accuracy vs Max Depth', fontsize=14, fontweight='bold')
ax2.legend(loc='best', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(range(2, 21, 2))

plt.tight_layout()
plt.savefig('decision_tree_depth_analysis.png', dpi=300, bbox_inches='tight')
print("\n" + "="*80)
print("CHART SAVED: decision_tree_depth_analysis.png")
print("="*80)

plt.show()

# -------------------------------------------------
# 6 DETAILED RESULTS TABLE
# -------------------------------------------------

print("\n" + "="*80)
print("DETAILED RESULTS TABLE")
print("="*80)
print(f"\n{'Depth':<8}{'Accuracy':<15}{'Std Dev':<15}{'ROC-AUC':<15}{'Std Dev':<15}")
print("-"*80)

for i, depth in enumerate(depths):
    marker = ""
    if depth == best_acc_depth and depth == best_roc_depth:
        marker = " <-- BEST for Both"
    elif depth == best_acc_depth:
        marker = " <-- BEST Accuracy"
    elif depth == best_roc_depth:
        marker = " <-- BEST ROC-AUC"
    
    print(f"{depth:<8}{accuracy_scores[i]:<15.4f}{accuracy_std[i]:<15.4f}{roc_auc_scores[i]:<15.4f}{roc_auc_std[i]:<15.4f}{marker}")

print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)
print(f"\nOptimal Max Depth: {best_acc_depth}")
print(f"  - Accuracy:  {best_acc_score:.4f} (+/- {accuracy_std[best_acc_idx]:.4f})")
print(f"  - ROC-AUC:   {roc_auc_scores[best_acc_idx]:.4f} (+/- {roc_auc_std[best_acc_idx]:.4f})")
print(f"\nThis depth provides the best balance between model performance")
print(f"and generalization for the German Credit Data.")
print("="*80)
