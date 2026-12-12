"""Day 4, step 4: ROC-AUC vs PR-AUC on imbalanced data.

Same 5%-positive data as Day 3. ROC-AUC looks great because it counts true
negatives, and there are thousands of easy ones. PR-AUC only looks at the
positive class, so it shows how hard the problem really is.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=5000, n_features=8, n_informative=4, n_redundant=2,
                           weights=[0.95, 0.05], class_sep=1.5, flip_y=0.01, random_state=42)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, _, y_train, _ = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)
scaler = StandardScaler().fit(X_train)
model = LogisticRegression(max_iter=1000).fit(scaler.transform(X_train), y_train)
p = model.predict_proba(scaler.transform(X_test))[:, 1]

roc = roc_auc_score(y_test, p)
pr = average_precision_score(y_test, p)
base = y_test.mean()
print(f"positives in test: {y_test.sum()} of {len(y_test)} ({base:.1%})")
print(f"ROC-AUC: {roc:.3f}   (a random model scores 0.5)")
print(f"PR-AUC (average precision): {pr:.3f}   (a random model scores {base:.3f}, the base rate)")

fpr, tpr, _ = roc_curve(y_test, p)
prec, rec, _ = precision_recall_curve(y_test, p)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "--", color="gray")
ax[0].set(title=f"ROC curve (AUC {roc:.2f})", xlabel="false positive rate", ylabel="true positive rate")
ax[1].plot(rec, prec); ax[1].axhline(base, ls="--", color="gray")
ax[1].set(title=f"Precision-recall curve (AP {pr:.2f})", xlabel="recall", ylabel="precision")
plt.tight_layout(); plt.savefig("roc_vs_pr.png", dpi=120)
print("saved roc_vs_pr.png")
