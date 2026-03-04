import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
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
print("MODEL COMPARISON: DECISION TREE vs RANDOM FOREST vs BAGGING")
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
# 3 DECISION TREE ANALYSIS (Max Depth 2-20)
# -------------------------------------------------

print("\n" + "="*80)
print("1. DECISION TREE ANALYSIS")
print("="*80)

dt_depths = range(2, 21)
dt_accuracy = []
dt_roc_auc = []

for depth in dt_depths:
    dt_model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42,
        min_samples_split=20,
        min_samples_leaf=10
    )
    
    acc_cv = cross_val_score(dt_model, X, y, cv=cv, scoring='accuracy')
    roc_cv = cross_val_score(dt_model, X, y, cv=cv, scoring='roc_auc')
    
    dt_accuracy.append(acc_cv.mean())
    dt_roc_auc.append(roc_cv.mean())
    
    print(f"Depth {depth:2d}: Accuracy = {acc_cv.mean():.4f} | ROC-AUC = {roc_cv.mean():.4f}")

best_dt_acc_idx = np.argmax(dt_accuracy)
best_dt_depth = list(dt_depths)[best_dt_acc_idx]
best_dt_accuracy = dt_accuracy[best_dt_acc_idx]
best_dt_roc = dt_roc_auc[best_dt_acc_idx]

print(f"\nBest Decision Tree:")
print(f"  Max Depth: {best_dt_depth}")
print(f"  Accuracy:  {best_dt_accuracy:.4f}")
print(f"  ROC-AUC:   {best_dt_roc:.4f}")

# -------------------------------------------------
# 4 RANDOM FOREST ANALYSIS (n_estimators: 10, 50, 100, 150, 200)
# -------------------------------------------------

print("\n" + "="*80)
print("2. RANDOM FOREST ANALYSIS")
print("="*80)

rf_n_estimators = [10, 50, 100, 150, 200]
rf_accuracy = []
rf_roc_auc = []
rf_params = []

for n_est in rf_n_estimators:
    rf_model = RandomForestClassifier(
        n_estimators=n_est,
        max_depth=10,
        random_state=42,
        min_samples_split=20,
        min_samples_leaf=10,
        n_jobs=-1
    )
    
    acc_cv = cross_val_score(rf_model, X, y, cv=cv, scoring='accuracy')
    roc_cv = cross_val_score(rf_model, X, y, cv=cv, scoring='roc_auc')
    
    rf_accuracy.append(acc_cv.mean())
    rf_roc_auc.append(roc_cv.mean())
    rf_params.append(n_est)
    
    print(f"n_estimators={n_est:3d}: Accuracy = {acc_cv.mean():.4f} | ROC-AUC = {roc_cv.mean():.4f}")

best_rf_acc_idx = np.argmax(rf_accuracy)
best_rf_n_est = rf_n_estimators[best_rf_acc_idx]
best_rf_accuracy = rf_accuracy[best_rf_acc_idx]
best_rf_roc = rf_roc_auc[best_rf_acc_idx]

print(f"\nBest Random Forest:")
print(f"  n_estimators: {best_rf_n_est}")
print(f"  Accuracy:     {best_rf_accuracy:.4f}")
print(f"  ROC-AUC:      {best_rf_roc:.4f}")

# -------------------------------------------------
# 5 BAGGING ANALYSIS (n_estimators: 10, 50, 100, 150, 200)
# -------------------------------------------------

print("\n" + "="*80)
print("3. BAGGING ANALYSIS")
print("="*80)

bag_n_estimators = [10, 50, 100, 150, 200]
bag_accuracy = []
bag_roc_auc = []
bag_params = []

for n_est in bag_n_estimators:
    bag_model = BaggingClassifier(
        estimator=DecisionTreeClassifier(max_depth=10, random_state=42),
        n_estimators=n_est,
        random_state=42,
        n_jobs=-1
    )
    
    acc_cv = cross_val_score(bag_model, X, y, cv=cv, scoring='accuracy')
    roc_cv = cross_val_score(bag_model, X, y, cv=cv, scoring='roc_auc')
    
    bag_accuracy.append(acc_cv.mean())
    bag_roc_auc.append(roc_cv.mean())
    bag_params.append(n_est)
    
    print(f"n_estimators={n_est:3d}: Accuracy = {acc_cv.mean():.4f} | ROC-AUC = {roc_cv.mean():.4f}")

best_bag_acc_idx = np.argmax(bag_accuracy)
best_bag_n_est = bag_n_estimators[best_bag_acc_idx]
best_bag_accuracy = bag_accuracy[best_bag_acc_idx]
best_bag_roc = bag_roc_auc[best_bag_acc_idx]

print(f"\nBest Bagging:")
print(f"  n_estimators: {best_bag_n_est}")
print(f"  Accuracy:     {best_bag_accuracy:.4f}")
print(f"  ROC-AUC:      {best_bag_roc:.4f}")

# -------------------------------------------------
# 6 COMPARISON OF ALL THREE MODELS
# -------------------------------------------------

print("\n" + "="*80)
print("MODEL COMPARISON SUMMARY")
print("="*80)

print(f"\n{'Model':<20}{'Best Param':<20}{'Accuracy':<15}{'ROC-AUC':<15}")
print("-"*80)
print(f"{'Decision Tree':<20}{'max_depth=' + str(best_dt_depth):<20}{best_dt_accuracy:<15.4f}{best_dt_roc:<15.4f}")
print(f"{'Random Forest':<20}{'n_estimators=' + str(best_rf_n_est):<20}{best_rf_accuracy:<15.4f}{best_rf_roc:<15.4f}")
print(f"{'Bagging':<20}{'n_estimators=' + str(best_bag_n_est):<20}{best_bag_accuracy:<15.4f}{best_bag_roc:<15.4f}")

# Determine winner
models_comparison = [
    ('Decision Tree', best_dt_accuracy, best_dt_roc),
    ('Random Forest', best_rf_accuracy, best_rf_roc),
    ('Bagging', best_bag_accuracy, best_bag_roc)
]

best_by_accuracy = max(models_comparison, key=lambda x: x[1])
best_by_roc = max(models_comparison, key=lambda x: x[2])

print("\n" + "="*80)
print("WINNER")
print("="*80)
print(f"\nBest Model by Accuracy: {best_by_accuracy[0]} ({best_by_accuracy[1]:.4f})")
print(f"Best Model by ROC-AUC:  {best_by_roc[0]} ({best_by_roc[2]:.4f})")

if best_by_accuracy[0] == best_by_roc[0]:
    print(f"\nOVERALL WINNER: {best_by_accuracy[0]}")
    print("This model performs best on both accuracy and ROC-AUC metrics.")
else:
    print(f"\nRECOMMENDATION: Consider {best_by_roc[0]} for better class discrimination")
    print("(ROC-AUC), or {best_by_accuracy[0]} for higher overall accuracy.")

# -------------------------------------------------
# 7 CREATE VISUALIZATION PLOTS
# -------------------------------------------------

fig = plt.figure(figsize=(18, 10))

# Plot 1: Decision Tree - ROC-AUC vs Max Depth
ax1 = plt.subplot(2, 3, 1)
ax1.plot(list(dt_depths), dt_roc_auc, marker='o', linewidth=2, markersize=8, color='blue')
ax1.axhline(y=max(dt_roc_auc), color='red', linestyle='--', linewidth=2)
ax1.scatter([best_dt_depth], [dt_roc_auc[best_dt_acc_idx]], color='red', s=200, zorder=5, marker='*')
ax1.set_xlabel('Max Depth', fontweight='bold')
ax1.set_ylabel('ROC-AUC Score', fontweight='bold')
ax1.set_title('Decision Tree: ROC-AUC vs Max Depth', fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xticks(range(2, 21, 2))

# Plot 2: Decision Tree - Accuracy vs Max Depth
ax2 = plt.subplot(2, 3, 2)
ax2.plot(list(dt_depths), dt_accuracy, marker='s', linewidth=2, markersize=8, color='green')
ax2.axhline(y=max(dt_accuracy), color='red', linestyle='--', linewidth=2)
ax2.scatter([best_dt_depth], [best_dt_accuracy], color='red', s=200, zorder=5, marker='*')
ax2.set_xlabel('Max Depth', fontweight='bold')
ax2.set_ylabel('Accuracy Score', fontweight='bold')
ax2.set_title('Decision Tree: Accuracy vs Max Depth', fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.set_xticks(range(2, 21, 2))

# Plot 3: Random Forest - Performance vs n_estimators
ax3 = plt.subplot(2, 3, 3)
ax3.plot(rf_n_estimators, rf_accuracy, marker='o', linewidth=2, markersize=8, color='green', label='Accuracy')
ax3.plot(rf_n_estimators, rf_roc_auc, marker='s', linewidth=2, markersize=8, color='blue', label='ROC-AUC')
ax3.set_xlabel('Number of Trees (n_estimators)', fontweight='bold')
ax3.set_ylabel('Score', fontweight='bold')
ax3.set_title('Random Forest: Performance vs n_estimators', fontweight='bold')
ax3.legend(loc='best')
ax3.grid(True, alpha=0.3)

# Plot 4: Bagging - Performance vs n_estimators
ax4 = plt.subplot(2, 3, 4)
ax4.plot(bag_n_estimators, bag_accuracy, marker='o', linewidth=2, markersize=8, color='green', label='Accuracy')
ax4.plot(bag_n_estimators, bag_roc_auc, marker='s', linewidth=2, markersize=8, color='blue', label='ROC-AUC')
ax4.set_xlabel('Number of Estimators (n_estimators)', fontweight='bold')
ax4.set_ylabel('Score', fontweight='bold')
ax4.set_title('Bagging: Performance vs n_estimators', fontweight='bold')
ax4.legend(loc='best')
ax4.grid(True, alpha=0.3)

# Plot 5: Overall Comparison - Accuracy
ax5 = plt.subplot(2, 3, 5)
models = ['Decision Tree', 'Random Forest', 'Bagging']
accuracy_comparison = [best_dt_accuracy, best_rf_accuracy, best_bag_accuracy]
colors = ['skyblue', 'lightgreen', 'lightcoral']
bars = ax5.bar(models, accuracy_comparison, color=colors, edgecolor='black', linewidth=2)
ax5.set_ylabel('Accuracy Score', fontweight='bold')
ax5.set_title('Model Comparison: Best Accuracy', fontweight='bold', fontsize=12)
ax5.set_ylim([0.65, 0.80])
ax5.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, acc in zip(bars, accuracy_comparison):
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height + 0.005,
             f'{acc:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

# Plot 6: Overall Comparison - ROC-AUC
ax6 = plt.subplot(2, 3, 6)
roc_comparison = [best_dt_roc, best_rf_roc, best_bag_roc]
bars = ax6.bar(models, roc_comparison, color=colors, edgecolor='black', linewidth=2)
ax6.set_ylabel('ROC-AUC Score', fontweight='bold')
ax6.set_title('Model Comparison: Best ROC-AUC', fontweight='bold', fontsize=12)
ax6.set_ylim([0.65, 0.80])
ax6.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, roc in zip(bars, roc_comparison):
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height + 0.005,
             f'{roc:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('model_comparison_all.png', dpi=300, bbox_inches='tight')
print("\n" + "="*80)
print("CHART SAVED: model_comparison_all.png")
print("="*80)

plt.show()

# -------------------------------------------------
# 8 FINAL DETAILED COMPARISON
# -------------------------------------------------

print("\n" + "="*80)
print("FINAL COMPARISON RESULTS")
print("="*80)

print("\nDECISION TREE (Best Configuration):")
print(f"  Parameter: max_depth = {best_dt_depth}")
print(f"  Accuracy:  {best_dt_accuracy:.4f}")
print(f"  ROC-AUC:   {best_dt_roc:.4f}")
print(f"  Pros:      Simple, interpretable, fast training")
print(f"  Cons:      May overfit, less stable")

print("\nRANDOM FOREST (Best Configuration):")
print(f"  Parameter: n_estimators = {best_rf_n_est}, max_depth = 10")
print(f"  Accuracy:  {best_rf_accuracy:.4f}")
print(f"  ROC-AUC:   {best_rf_roc:.4f}")
print(f"  Pros:      Handles overfitting well, good generalization")
print(f"  Cons:      Less interpretable, slower training")

print("\nBAGGING (Best Configuration):")
print(f"  Parameter: n_estimators = {best_bag_n_est}, base = DecisionTree(max_depth=10)")
print(f"  Accuracy:  {best_bag_accuracy:.4f}")
print(f"  ROC-AUC:   {best_bag_roc:.4f}")
print(f"  Pros:      Reduces variance, improves stability")
print(f"  Cons:      Moderate complexity, slower than single tree")

# Calculate improvements
print("\n" + "="*80)
print("PERFORMANCE IMPROVEMENTS")
print("="*80)

rf_vs_dt_acc = ((best_rf_accuracy - best_dt_accuracy) / best_dt_accuracy) * 100
rf_vs_dt_roc = ((best_rf_roc - best_dt_roc) / best_dt_roc) * 100

bag_vs_dt_acc = ((best_bag_accuracy - best_dt_accuracy) / best_dt_accuracy) * 100
bag_vs_dt_roc = ((best_bag_roc - best_dt_roc) / best_dt_roc) * 100

print(f"\nRandom Forest vs Decision Tree:")
print(f"  Accuracy improvement:  {rf_vs_dt_acc:+.2f}%")
print(f"  ROC-AUC improvement:   {rf_vs_dt_roc:+.2f}%")

print(f"\nBagging vs Decision Tree:")
print(f"  Accuracy improvement:  {bag_vs_dt_acc:+.2f}%")
print(f"  ROC-AUC improvement:   {bag_vs_dt_roc:+.2f}%")

print("\n" + "="*80)
print("FINAL RECOMMENDATION")
print("="*80)

# Find overall best
all_models = [
    ('Decision Tree', best_dt_accuracy, best_dt_roc),
    ('Random Forest', best_rf_accuracy, best_rf_roc),
    ('Bagging', best_bag_accuracy, best_bag_roc)
]

best_overall = max(all_models, key=lambda x: (x[1] + x[2]) / 2)  # Average of accuracy and ROC-AUC

print(f"\nBEST OVERALL MODEL: {best_overall[0]}")
print(f"  - Accuracy: {best_overall[1]:.4f}")
print(f"  - ROC-AUC:  {best_overall[2]:.4f}")
print(f"\nUse this model for German Credit Risk Prediction!")
print("="*80)
