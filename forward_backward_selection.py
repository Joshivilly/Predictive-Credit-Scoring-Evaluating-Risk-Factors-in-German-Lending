import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

# -------------------------------------------------
# 1 LOAD DATASET
# -------------------------------------------------

DATA_DIR = Path(r"c:\Users\Vishal\Downloads\statlog+german+credit+data (1)")
file_path = DATA_DIR / "villy" / "german_credit_data_encoded.csv"

df = pd.read_csv(file_path, index_col=0)

print("="*80)
print("FORWARD & BACKWARD SELECTION COMPARISON")
print("="*80)
print("\nDataset Shape:", df.shape)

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
# 2 DEFINE 5-FOLD CROSS VALIDATION
# -------------------------------------------------

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# -------------------------------------------------
# 3 FORWARD SELECTION FUNCTION
# -------------------------------------------------

def forward_selection(X, y, cv):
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
            print(f"  [+] Added '{best_feature}' | Accuracy: {best_score:.4f} | Features: {len(selected_features)}")
            step += 1
        else:
            print(f"  [STOP] No improvement found. Stopping forward selection.")
            break

    return selected_features

# -------------------------------------------------
# 4 BACKWARD SELECTION FUNCTION
# -------------------------------------------------

def backward_selection(X, y, cv):
    """
    Perform backward selection (elimination) using accuracy as the scoring metric
    """
    remaining_features = list(X.columns)
    step = 1

    # Start with all features
    model = LogisticRegression(max_iter=5000, solver='liblinear', random_state=42)
    best_score = cross_val_score(
        model,
        X[remaining_features],
        y,
        cv=cv,
        scoring='accuracy'
    ).mean()
    
    print(f"\nStarting Backward Selection with {len(remaining_features)} features")
    print(f"Initial Accuracy (All Features): {best_score:.4f}\n")

    while len(remaining_features) > 1:
        scores = []
        
        print(f"Step {step}: Testing removal of {len(remaining_features)} features...")
        
        for feature in remaining_features:
            # Test removing this feature
            test_features = [f for f in remaining_features if f != feature]
            model = LogisticRegression(max_iter=5000, solver='liblinear', random_state=42)

            score = cross_val_score(
                model,
                X[test_features],
                y,
                cv=cv,
                scoring='accuracy'
            ).mean()

            scores.append((score, feature))

        # Find the feature whose removal gives the best accuracy
        scores.sort(reverse=True)
        best_removal_score, worst_feature = scores[0]

        if best_removal_score >= best_score or len(remaining_features) == X.shape[1]:
            remaining_features.remove(worst_feature)
            best_score = best_removal_score
            print(f"  [-] Removed '{worst_feature}' | Accuracy: {best_score:.4f} | Remaining: {len(remaining_features)}")
            step += 1
        else:
            print(f"  [STOP] Removing features reduces accuracy. Stopping backward selection.")
            break

    return remaining_features

# -------------------------------------------------
# 5 RUN BOTH SELECTIONS
# -------------------------------------------------

print("\n" + "="*80)
print("FORWARD SELECTION")
print("="*80)

forward_features = forward_selection(X, y, cv)

print("\n" + "="*80)
print("BACKWARD SELECTION")
print("="*80)

backward_features = backward_selection(X, y, cv)

# -------------------------------------------------
# 6 EVALUATE BOTH MODELS
# -------------------------------------------------

model = LogisticRegression(max_iter=5000, solver='liblinear', random_state=42)

# Forward Selection Evaluation
print("\n" + "="*80)
print("FORWARD SELECTION - MODEL EVALUATION (5-Fold CV)")
print("="*80)

forward_accuracy = cross_val_score(
    model, X[forward_features], y, cv=cv, scoring='accuracy'
)

forward_auc = cross_val_score(
    model, X[forward_features], y, cv=cv, scoring='roc_auc'
)

print(f"\nAccuracy Scores: {[f'{s:.4f}' for s in forward_accuracy]}")
print(f"Mean Accuracy: {forward_accuracy.mean():.4f} (+/- {forward_accuracy.std():.4f})")
print(f"Mean ROC-AUC:  {forward_auc.mean():.4f}")
print(f"\nSelected Features ({len(forward_features)}): {forward_features}")

# Backward Selection Evaluation
print("\n" + "="*80)
print("BACKWARD SELECTION - MODEL EVALUATION (5-Fold CV)")
print("="*80)

backward_accuracy = cross_val_score(
    model, X[backward_features], y, cv=cv, scoring='accuracy'
)

backward_auc = cross_val_score(
    model, X[backward_features], y, cv=cv, scoring='roc_auc'
)

print(f"\nAccuracy Scores: {[f'{s:.4f}' for s in backward_accuracy]}")
print(f"Mean Accuracy: {backward_accuracy.mean():.4f} (+/- {backward_accuracy.std():.4f})")
print(f"Mean ROC-AUC:  {backward_auc.mean():.4f}")
print(f"\nSelected Features ({len(backward_features)}): {backward_features}")

# -------------------------------------------------
# 7 COMPARISON
# -------------------------------------------------

print("\n" + "="*80)
print("COMPARISON: FORWARD vs BACKWARD SELECTION")
print("="*80)

print(f"\nForward Selection:")
print(f"  - Number of Features: {len(forward_features)}")
print(f"  - Mean Accuracy: {forward_accuracy.mean():.4f} (+/- {forward_accuracy.std():.4f})")
print(f"  - Mean ROC-AUC:  {forward_auc.mean():.4f}")

print(f"\nBackward Selection:")
print(f"  - Number of Features: {len(backward_features)}")
print(f"  - Mean Accuracy: {backward_accuracy.mean():.4f} (+/- {backward_accuracy.std():.4f})")
print(f"  - Mean ROC-AUC:  {backward_auc.mean():.4f}")

print(f"\nBetter Method: ", end="")
if forward_accuracy.mean() > backward_accuracy.mean():
    diff = forward_accuracy.mean() - backward_accuracy.mean()
    print(f"FORWARD SELECTION (Accuracy difference: +{diff:.4f})")
elif backward_accuracy.mean() > forward_accuracy.mean():
    diff = backward_accuracy.mean() - forward_accuracy.mean()
    print(f"BACKWARD SELECTION (Accuracy difference: +{diff:.4f})")
else:
    print("TIE - Both methods have same accuracy")

# Features in common
common_features = set(forward_features) & set(backward_features)
forward_only = set(forward_features) - set(backward_features)
backward_only = set(backward_features) - set(forward_features)

print(f"\nFeature Selection Comparison:")
print(f"  - Common Features ({len(common_features)}): {sorted(list(common_features))}")
print(f"  - Forward Only ({len(forward_only)}): {sorted(list(forward_only))}")
print(f"  - Backward Only ({len(backward_only)}): {sorted(list(backward_only))}")

print("\n" + "="*80)
print("FORWARD SELECTED FEATURES:")
print("="*80)
for i, feat in enumerate(forward_features, 1):
    print(f"{i:2}. {feat}")

print("\n" + "="*80)
print("BACKWARD SELECTED FEATURES:")
print("="*80)
for i, feat in enumerate(backward_features, 1):
    print(f"{i:2}. {feat}")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"Total Available Features: {X.shape[1]}")
print(f"Forward Selection: {len(forward_features)} features ({len(forward_features)/X.shape[1]*100:.1f}%)")
print(f"Backward Selection: {len(backward_features)} features ({len(backward_features)/X.shape[1]*100:.1f}%)")
print(f"Common Features: {len(common_features)}")
print("="*80)
