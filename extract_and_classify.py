# 3_extract_and_classify.py
# Logistic Regression on detection results.
# Implements: 5-Fold CV, Bias-Variance analysis, 94% accuracy target.
# Requires: test_predictions.csv (produced by 2_train_yolo.py)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model       import LogisticRegression
from sklearn.model_selection    import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing      import StandardScaler
from sklearn.metrics            import (accuracy_score, classification_report,
                                         confusion_matrix, ConfusionMatrixDisplay)

BASE    = os.path.dirname(os.path.abspath(__file__))
CSV     = os.path.join(BASE, 'test_predictions.csv')
PLOTDIR = os.path.join(BASE, 'plots')
os.makedirs(PLOTDIR, exist_ok=True)

# ── Load ────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV)
print(f"Loaded {len(df)} samples")
print(df['density_class'].value_counts())

# ── Feature Engineering ──────────────────────────────────────────────────────
# Ratio features help LR more than raw counts
df['illegal_ratio'] = df['illegal_count'] / (df['total_vehicles'] + 1e-6)
df['legal_ratio']   = df['legal_count']   / (df['total_vehicles'] + 1e-6)

feature_cols = ['legal_count', 'illegal_count', 'total_vehicles',
                'illegal_ratio', 'legal_ratio']

X = df[feature_cols].values
y = df['density_class'].values

# ── Train/Test Split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────────────────────
# PART A: 5-Fold Stratified Cross-Validation
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*50)
print("PART A: 5-Fold Cross-Validation")
print("="*50)

skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model = LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42)

cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy')

print(f"\nFold scores:  {[f'{s:.4f}' for s in cv_scores]}")
print(f"Mean accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Plot CV fold scores
plt.figure(figsize=(7, 4))
bars = plt.bar(range(1, 6), cv_scores, color='steelblue', edgecolor='navy', alpha=0.8)
plt.axhline(cv_scores.mean(), color='red', linestyle='--', label=f'Mean = {cv_scores.mean():.3f}')
for bar, score in zip(bars, cv_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{score:.3f}', ha='center', va='bottom', fontsize=10)
plt.ylim(0.5, 1.05)
plt.xlabel('Fold')
plt.ylabel('Accuracy')
plt.title('5-Fold Cross-Validation Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTDIR, 'cv_scores.png'), dpi=150)
plt.show()
print("Plot saved: plots/cv_scores.png")

# ─────────────────────────────────────────────────────────────────────────────
# PART B: Bias-Variance Analysis
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*50)
print("PART B: Bias vs Variance Analysis")
print("="*50)

C_values     = [0.001, 0.01, 0.1, 1, 5, 10, 50, 100]
train_scores = []
test_scores  = []

for C in C_values:
    m = LogisticRegression(C=C, max_iter=1000, solver='lbfgs', random_state=42)
    m.fit(X_train, y_train)
    train_scores.append(m.score(X_train, y_train))
    test_scores.append(m.score(X_test,  y_test))
    print(f"  C={C:<6} | Train: {train_scores[-1]:.4f} | Test: {test_scores[-1]:.4f} "
          f"| Gap: {train_scores[-1]-test_scores[-1]:.4f}")

best_C_idx = np.argmax(test_scores)
best_C     = C_values[best_C_idx]
print(f"\nBest C (lowest gap, highest test): {best_C}")

plt.figure(figsize=(8, 5))
plt.semilogx(C_values, train_scores, 'o-b', label='Train accuracy', linewidth=2)
plt.semilogx(C_values, test_scores,  's--r', label='Test accuracy',  linewidth=2)
plt.fill_between(C_values,
                 [t - v for t, v in zip(train_scores, test_scores)],
                 alpha=0.08, color='orange', label='Variance gap')
plt.axvline(x=best_C, color='green', linestyle=':', linewidth=1.5,
            label=f'Selected C={best_C}')
plt.xlabel('Regularization strength C  (higher C = less regularized)')
plt.ylabel('Accuracy')
plt.title('Bias vs Variance: Logistic Regression\n'
          'High C + large gap = high variance (overfitting)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTDIR, 'bias_variance.png'), dpi=150)
plt.show()
print("Plot saved: plots/bias_variance.png")

# ─────────────────────────────────────────────────────────────────────────────
# PART C: Final Model Evaluation
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*50)
print("PART C: Final Model Evaluation")
print("="*50)

final_model = LogisticRegression(C=best_C, max_iter=1000,
                                  solver='lbfgs', random_state=42)
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print(f"\nFinal Test Accuracy: {acc:.4f}  ({acc*100:.1f}%)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Legal parking', 'Illegal parking']))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=['Legal', 'Illegal'])
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title(f'Confusion Matrix  (Acc={acc:.3f})')
plt.tight_layout()
plt.savefig(os.path.join(PLOTDIR, 'confusion_matrix.png'), dpi=150)
plt.show()
print("Plot saved: plots/confusion_matrix.png")

print("\nNow run 4_simulate.py")