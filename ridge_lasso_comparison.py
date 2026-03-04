import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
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
print("RIDGE vs LASSO LOGISTIC REGRESSION COMPARISON")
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
print(f"Feature Names: {X.columns.tolist()}")

# -------------------------------------------------
# 2 STANDARDIZE FEATURES (Important for regularization)
# -------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("\nFeatures have been standardized for regularization.")

# -------------------------------------------------
# 3 DEFINE 5-FOLD CROSS VALIDATION
# -------------------------------------------------

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# -------------------------------------------------
# 4 TEST RIDGE LOGISTIC REGRESSION WITH DIFFERENT LAMBDAS
# -------------------------------------------------

# Lambda values (C = 1/lambda, so smaller C = stronger regularization)
# Test a wide range of lambda values
lambda_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
C_values = [1/lam for lam in lambda_values]

ridge_accuracy = []
ridge_roc_auc = []
ridge_accuracy_std = []
ridge_roc_auc_std = []

print("\n" + "="*80)
print("RIDGE LOGISTIC REGRESSION (L2 Regularization)")
print("="*80)
print(f"\n{'Lambda':<12}{'C (1/Lambda)':<15}{'Accuracy':<15}{'Std Dev':<15}{'ROC-AUC':<15}{'Std Dev':<15}")
print("-"*80)

for lam, C in zip(lambda_values, C_values):
    # Ridge uses penalty='l2'
    model = LogisticRegression(
        penalty='l2',
        C=C,
        solver='liblinear',
        max_iter=5000,
        random_state=42
    )
    
    # Calculate accuracy
    acc_cv = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
    ridge_accuracy.append(acc_cv.mean())
    ridge_accuracy_std.append(acc_cv.std())
    
    # Calculate ROC-AUC
    roc_cv = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')
    ridge_roc_auc.append(roc_cv.mean())
    ridge_roc_auc_std.append(roc_cv.std())
    
    print(f"{lam:<12.3f}{C:<15.6f}{acc_cv.mean():<15.4f}{acc_cv.std():<15.4f}{roc_cv.mean():<15.4f}{roc_cv.std():<15.4f}")

# -------------------------------------------------
# 5 TEST LASSO LOGISTIC REGRESSION WITH DIFFERENT LAMBDAS
# -------------------------------------------------

lasso_accuracy = []
lasso_roc_auc = []
lasso_accuracy_std = []
lasso_roc_auc_std = []

print("\n" + "="*80)
print("LASSO LOGISTIC REGRESSION (L1 Regularization)")
print("="*80)
print(f"\n{'Lambda':<12}{'C (1/Lambda)':<15}{'Accuracy':<15}{'Std Dev':<15}{'ROC-AUC':<15}{'Std Dev':<15}")
print("-"*80)

for lam, C in zip(lambda_values, C_values):
    # Lasso uses penalty='l1'
    model = LogisticRegression(
        penalty='l1',
        C=C,
        solver='liblinear',
        max_iter=5000,
        random_state=42
    )
    
    # Calculate accuracy
    acc_cv = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
    lasso_accuracy.append(acc_cv.mean())
    lasso_accuracy_std.append(acc_cv.std())
    
    # Calculate ROC-AUC
    roc_cv = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')
    lasso_roc_auc.append(roc_cv.mean())
    lasso_roc_auc_std.append(roc_cv.std())
    
    print(f"{lam:<12.3f}{C:<15.6f}{acc_cv.mean():<15.4f}{acc_cv.std():<15.4f}{roc_cv.mean():<15.4f}{roc_cv.std():<15.4f}")

# -------------------------------------------------
# 6 FIND BEST LAMBDAS
# -------------------------------------------------

best_ridge_acc_idx = np.argmax(ridge_accuracy)
best_ridge_roc_idx = np.argmax(ridge_roc_auc)
best_ridge_lambda = lambda_values[best_ridge_acc_idx]
best_ridge_acc = ridge_accuracy[best_ridge_acc_idx]
best_ridge_roc = ridge_roc_auc[best_ridge_roc_idx]

best_lasso_acc_idx = np.argmax(lasso_accuracy)
best_lasso_roc_idx = np.argmax(lasso_roc_auc)
best_lasso_lambda = lambda_values[best_lasso_acc_idx]
best_lasso_acc = lasso_accuracy[best_lasso_acc_idx]
best_lasso_roc = lasso_roc_auc[best_lasso_roc_idx]

print("\n" + "="*80)
print("BEST MODELS FOUND")
print("="*80)

print(f"\nBEST RIDGE MODEL:")
print(f"  Lambda (Regularization):  {best_ridge_lambda}")
print(f"  C (1/Lambda):             {1/best_ridge_lambda:.6f}")
print(f"  Accuracy:                 {best_ridge_acc:.4f} (+/- {ridge_accuracy_std[best_ridge_acc_idx]:.4f})")
print(f"  Best ROC-AUC:             {best_ridge_roc:.4f} (at lambda={lambda_values[best_ridge_roc_idx]})")

print(f"\nBEST LASSO MODEL:")
print(f"  Lambda (Regularization):  {best_lasso_lambda}")
print(f"  C (1/Lambda):             {1/best_lasso_lambda:.6f}")
print(f"  Accuracy:                 {best_lasso_acc:.4f} (+/- {lasso_accuracy_std[best_lasso_acc_idx]:.4f})")
print(f"  Best ROC-AUC:             {best_lasso_roc:.4f} (at lambda={lambda_values[best_lasso_roc_idx]})")

# -------------------------------------------------
# 7 CHECK FEATURE SELECTION (LASSO)
# -------------------------------------------------

# Lasso performs feature selection by setting some coefficients to zero
best_lasso_model = LogisticRegression(
    penalty='l1',
    C=1/best_lasso_lambda,
    solver='liblinear',
    max_iter=5000,
    random_state=42
)
best_lasso_model.fit(X_scaled, y)

# Get non-zero coefficients
non_zero_features = np.sum(best_lasso_model.coef_[0] != 0)
selected_features = X.columns[best_lasso_model.coef_[0] != 0].tolist()

print("\n" + "="*80)
print("LASSO FEATURE SELECTION")
print("="*80)
print(f"\nTotal Features Available: {X.shape[1]}")
print(f"Features Selected by Lasso: {non_zero_features}")
print(f"Features Eliminated: {X.shape[1] - non_zero_features}")
print(f"\nSelected Features: {selected_features}")

# -------------------------------------------------
# 8 CREATE PLOTS
# -------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: ROC-AUC vs Lambda
ax1 = axes[0, 0]
ax1.plot(lambda_values, ridge_roc_auc, marker='o', linewidth=2, markersize=8, 
         color='blue', label='Ridge (L2)')
ax1.plot(lambda_values, lasso_roc_auc, marker='s', linewidth=2, markersize=8, 
         color='orange', label='Lasso (L1)')
ax1.scatter([lambda_values[best_ridge_roc_idx]], [best_ridge_roc], 
           color='blue', s=200, zorder=5, marker='*', edgecolors='black', linewidths=2)
ax1.scatter([lambda_values[best_lasso_roc_idx]], [best_lasso_roc], 
           color='orange', s=200, zorder=5, marker='*', edgecolors='black', linewidths=2)
ax1.set_xscale('log')
ax1.set_xlabel('Lambda (Regularization Strength)', fontsize=12, fontweight='bold')
ax1.set_ylabel('ROC-AUC Score', fontsize=12, fontweight='bold')
ax1.set_title('ROC-AUC vs Lambda (Regularization)', fontsize=14, fontweight='bold')
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)

# Plot 2: Accuracy vs Lambda
ax2 = axes[0, 1]
ax2.plot(lambda_values, ridge_accuracy, marker='o', linewidth=2, markersize=8, 
         color='green', label='Ridge (L2)')
ax2.plot(lambda_values, lasso_accuracy, marker='s', linewidth=2, markersize=8, 
         color='red', label='Lasso (L1)')
ax2.scatter([lambda_values[best_ridge_acc_idx]], [best_ridge_acc], 
           color='green', s=200, zorder=5, marker='*', edgecolors='black', linewidths=2)
ax2.scatter([lambda_values[best_lasso_acc_idx]], [best_lasso_acc], 
           color='red', s=200, zorder=5, marker='*', edgecolors='black', linewidths=2)
ax2.set_xscale('log')
ax2.set_xlabel('Lambda (Regularization Strength)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Accuracy Score', fontsize=12, fontweight='bold')
ax2.set_title('Accuracy vs Lambda (Regularization)', fontsize=14, fontweight='bold')
ax2.legend(loc='best', fontsize=10)
ax2.grid(True, alpha=0.3)

# Plot 3: Ridge - Accuracy and ROC-AUC together
ax3 = axes[1, 0]
ax3.plot(lambda_values, ridge_accuracy, marker='o', linewidth=2, markersize=8, 
         color='green', label='Accuracy')
ax3.plot(lambda_values, ridge_roc_auc, marker='s', linewidth=2, markersize=8, 
         color='blue', label='ROC-AUC')
ax3.set_xscale('log')
ax3.set_xlabel('Lambda (Regularization Strength)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Score', fontsize=12, fontweight='bold')
ax3.set_title('RIDGE: Accuracy & ROC-AUC vs Lambda', fontsize=14, fontweight='bold')
ax3.legend(loc='best', fontsize=10)
ax3.grid(True, alpha=0.3)

# Plot 4: Lasso - Accuracy and ROC-AUC together
ax4 = axes[1, 1]
ax4.plot(lambda_values, lasso_accuracy, marker='o', linewidth=2, markersize=8, 
         color='red', label='Accuracy')
ax4.plot(lambda_values, lasso_roc_auc, marker='s', linewidth=2, markersize=8, 
         color='orange', label='ROC-AUC')
ax4.set_xscale('log')
ax4.set_xlabel('Lambda (Regularization Strength)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Score', fontsize=12, fontweight='bold')
ax4.set_title('LASSO: Accuracy & ROC-AUC vs Lambda', fontsize=14, fontweight='bold')
ax4.legend(loc='best', fontsize=10)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ridge_lasso_comparison.png', dpi=300, bbox_inches='tight')
print("\n" + "="*80)
print("CHART SAVED: ridge_lasso_comparison.png")
print("="*80)

plt.show()

# -------------------------------------------------
# 9 COMPARISON
# -------------------------------------------------

print("\n" + "="*80)
print("RIDGE vs LASSO COMPARISON")
print("="*80)

print(f"\nRIDGE (L2 Regularization):")
print(f"  Best Lambda:      {best_ridge_lambda}")
print(f"  Best Accuracy:    {best_ridge_acc:.4f} (+/- {ridge_accuracy_std[best_ridge_acc_idx]:.4f})")
print(f"  Best ROC-AUC:     {best_ridge_roc:.4f}")
print(f"  Features Used:    ALL {X.shape[1]} features (shrinks coefficients)")

print(f"\nLASSO (L1 Regularization):")
print(f"  Best Lambda:      {best_lasso_lambda}")
print(f"  Best Accuracy:    {best_lasso_acc:.4f} (+/- {lasso_accuracy_std[best_lasso_acc_idx]:.4f})")
print(f"  Best ROC-AUC:     {best_lasso_roc:.4f}")
print(f"  Features Used:    {non_zero_features} out of {X.shape[1]} (performs feature selection)")
print(f"  Features Eliminated: {X.shape[1] - non_zero_features}")

print("\n" + "="*80)
print("WINNER DETERMINATION")
print("="*80)

# Determine winner
ridge_score = best_ridge_acc
lasso_score = best_lasso_acc

if ridge_score > lasso_score:
    diff = ridge_score - lasso_score
    winner = "RIDGE"
    print(f"\nWINNER: RIDGE REGRESSION")
    print(f"  Accuracy Advantage: +{diff:.4f} ({diff*100:.2f}%)")
elif lasso_score > ridge_score:
    diff = lasso_score - ridge_score
    winner = "LASSO"
    print(f"\nWINNER: LASSO REGRESSION")
    print(f"  Accuracy Advantage: +{diff:.4f} ({diff*100:.2f}%)")
else:
    winner = "TIE"
    print(f"\nRESULT: TIE - Both models have equal accuracy")

# ROC-AUC comparison
if best_ridge_roc > best_lasso_roc:
    roc_diff = best_ridge_roc - best_lasso_roc
    print(f"\nROC-AUC: RIDGE is better by +{roc_diff:.4f}")
elif best_lasso_roc > best_ridge_roc:
    roc_diff = best_lasso_roc - best_ridge_roc
    print(f"\nROC-AUC: LASSO is better by +{roc_diff:.4f}")
else:
    print(f"\nROC-AUC: TIE")

# -------------------------------------------------
# 10 DETAILED RESULTS TABLE
# -------------------------------------------------

print("\n" + "="*80)
print("DETAILED COMPARISON TABLE")
print("="*80)

print(f"\n{'Lambda':<10}{'RIDGE Acc':<15}{'RIDGE AUC':<15}{'LASSO Acc':<15}{'LASSO AUC':<15}{'Better Model':<15}")
print("-"*80)

for i, lam in enumerate(lambda_values):
    ridge_better_acc = ridge_accuracy[i] > lasso_accuracy[i]
    ridge_better_roc = ridge_roc_auc[i] > lasso_roc_auc[i]
    
    if ridge_better_acc and ridge_better_roc:
        better = "RIDGE"
    elif not ridge_better_acc and not ridge_better_roc:
        better = "LASSO"
    else:
        better = "Mixed"
    
    marker = ""
    if lam == best_ridge_lambda or lam == best_lasso_lambda:
        marker = " *"
    
    print(f"{lam:<10.3f}{ridge_accuracy[i]:<15.4f}{ridge_roc_auc[i]:<15.4f}{lasso_accuracy[i]:<15.4f}{lasso_roc_auc[i]:<15.4f}{better:<15}{marker}")

print("\n* = Best lambda for that model")

# -------------------------------------------------
# 11 RECOMMENDATIONS
# -------------------------------------------------

print("\n" + "="*80)
print("RECOMMENDATIONS")
print("="*80)

print("\nRIDGE LOGISTIC REGRESSION:")
print(f"  + Uses all {X.shape[1]} features")
print(f"  + Shrinks coefficients without eliminating features")
print(f"  + Best for when all features contribute information")
print(f"  + Optimal Lambda: {best_ridge_lambda}")

print("\nLASSO LOGISTIC REGRESSION:")
print(f"  + Performs automatic feature selection")
print(f"  + Selects {non_zero_features} out of {X.shape[1]} features")
print(f"  + Eliminates {X.shape[1] - non_zero_features} less important features")
print(f"  + Best for interpretability and sparse models")
print(f"  + Optimal Lambda: {best_lasso_lambda}")

print(f"\nFINAL RECOMMENDATION: Use {winner}")
if winner == "LASSO":
    print(f"  Lasso provides better accuracy ({best_lasso_acc:.4f}) with fewer features")
    print(f"  Selected features: {selected_features}")
elif winner == "RIDGE":
    print(f"  Ridge provides better accuracy ({best_ridge_acc:.4f})")
    print(f"  Uses all features with regularization")

print("\n" + "="*80)
print("SELECTED FEATURES BY LASSO")
print("="*80)
print(f"\nFeatures kept by Lasso (lambda={best_lasso_lambda}):")
for i, feat in enumerate(selected_features, 1):
    coef = best_lasso_model.coef_[0][X.columns.get_loc(feat)]
    print(f"  {i:2d}. {feat:<40} (Coefficient: {coef:>8.4f})")

eliminated_features = [f for f in X.columns if f not in selected_features]
print(f"\nFeatures eliminated by Lasso:")
for i, feat in enumerate(eliminated_features, 1):
    print(f"  {i:2d}. {feat}")

print("="*80)
