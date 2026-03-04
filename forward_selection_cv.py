import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

# -------------------------------------------------
# 1️⃣ Load Dataset
# -------------------------------------------------

DATA_DIR = Path(r"c:\Users\Vishal\Downloads\statlog+german+credit+data (1)")
file_path = DATA_DIR / "villy" / "german_credit_data_encoded.csv"

df = pd.read_csv(file_path, index_col=0)

print("Shape of dataset:", df.shape)
print("Columns in dataset:")
print(df.columns.tolist())

# -------------------------------------------------
# 2️⃣ Convert Target Variable
# -------------------------------------------------
# Use Risk_bad as target (1 = Bad, 0 = Good)

df["target"] = df["Risk_bad"].astype(int)

print("\nTarget Distribution:")
print(df["target"].value_counts())

# Drop target-related columns for features
X = df.drop(["target", "Risk_bad", "Risk_good"], axis=1)
y = df["target"]

# -------------------------------------------------
# 3️⃣ Define 5-Fold Cross Validation
# -------------------------------------------------

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# -------------------------------------------------
# 4️⃣ Forward Selection Function
# -------------------------------------------------

def forward_selection_with_accuracy(X, y, cv):
    """
    Perform forward selection using accuracy as the scoring metric
    """
    remaining_features = list(X.columns)
    selected_features = []
    best_score = 0
    step = 1

    while remaining_features:
        scores = []
        
        print(f"\nStep {step}: Evaluating {len(remaining_features)} remaining features...")
        
        for feature in remaining_features:
            model = LogisticRegression(max_iter=5000, solver='liblinear', random_state=42)
            current_features = selected_features + [feature]

            score = cross_val_score(
                model,
                X[current_features],
                y,
                cv=cv,
                scoring='accuracy'
            ).mean()

            scores.append((score, feature))

        scores.sort(reverse=True)
        best_new_score, best_feature = scores[0]

        if best_new_score > best_score:
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)
            best_score = best_new_score
            print(f"  ✓ Added '{best_feature}' | Accuracy: {best_score:.4f} | Total features: {len(selected_features)}")
            step += 1
        else:
            print(f"  ✗ No improvement found. Stopping forward selection.")
            break

    return selected_features, best_score

# -------------------------------------------------
# 5️⃣ Run Forward Selection
# -------------------------------------------------

print("\n" + "="*70)
print("FORWARD SELECTION WITH LOGISTIC REGRESSION (5-Fold Cross-Validation)")
print("="*70)

forward_features, best_score = forward_selection_with_accuracy(X, y, cv)

print("\n" + "="*70)
print("SELECTED FEATURES:")
print("="*70)
print(forward_features)
print(f"\nTotal features selected: {len(forward_features)}")

# -------------------------------------------------
# 6️⃣ Evaluate Final Model with 5-Fold CV
# -------------------------------------------------

final_model = LogisticRegression(max_iter=5000, solver='liblinear', random_state=42)

accuracy_scores = cross_val_score(
    final_model,
    X[forward_features],
    y,
    cv=cv,
    scoring='accuracy'
)

auc_scores = cross_val_score(
    final_model,
    X[forward_features],
    y,
    cv=cv,
    scoring='roc_auc'
)

precision_scores = cross_val_score(
    final_model,
    X[forward_features],
    y,
    cv=cv,
    scoring='precision'
)

recall_scores = cross_val_score(
    final_model,
    X[forward_features],
    y,
    cv=cv,
    scoring='recall'
)

f1_scores = cross_val_score(
    final_model,
    X[forward_features],
    y,
    cv=cv,
    scoring='f1'
)

# -------------------------------------------------
# 7️⃣ Display Results
# -------------------------------------------------

print("\n" + "="*70)
print("FINAL MODEL PERFORMANCE (5-Fold Cross-Validation)")
print("="*70)

print(f"\n📊 Accuracy Scores (per fold):")
for i, score in enumerate(accuracy_scores, 1):
    print(f"   Fold {i}: {score:.4f}")
print(f"   Mean: {accuracy_scores.mean():.4f} (+/- {accuracy_scores.std():.4f})")

print(f"\n📊 ROC-AUC Scores (per fold):")
for i, score in enumerate(auc_scores, 1):
    print(f"   Fold {i}: {score:.4f}")
print(f"   Mean: {auc_scores.mean():.4f} (+/- {auc_scores.std():.4f})")

print(f"\n📊 Precision Scores (per fold):")
for i, score in enumerate(precision_scores, 1):
    print(f"   Fold {i}: {score:.4f}")
print(f"   Mean: {precision_scores.mean():.4f} (+/- {precision_scores.std():.4f})")

print(f"\n📊 Recall Scores (per fold):")
for i, score in enumerate(recall_scores, 1):
    print(f"   Fold {i}: {score:.4f}")
print(f"   Mean: {recall_scores.mean():.4f} (+/- {recall_scores.std():.4f})")

print(f"\n📊 F1 Scores (per fold):")
for i, score in enumerate(f1_scores, 1):
    print(f"   Fold {i}: {score:.4f}")
print(f"   Mean: {f1_scores.mean():.4f} (+/- {f1_scores.std():.4f})")

print("\n" + "="*70)
print("SUMMARY:")
print("="*70)
print(f"✓ Model: Logistic Regression")
print(f"✓ Features Selected: {len(forward_features)}")
print(f"✓ Cross-Validation: 5-Fold Stratified")
print(f"\n✓ Mean Accuracy: {accuracy_scores.mean():.4f}")
print(f"✓ Mean ROC-AUC:  {auc_scores.mean():.4f}")
print(f"✓ Mean Precision: {precision_scores.mean():.4f}")
print(f"✓ Mean Recall:    {recall_scores.mean():.4f}")
print(f"✓ Mean F1-Score:  {f1_scores.mean():.4f}")
print("="*70)
