"""Day 3, step 2: why accuracy lies on imbalanced data, and what the 0.5 threshold hides.

Only 5% of rows are positive (think fraud, churn or a rare defect). A model that
always says "no" already scores 95% accuracy, so accuracy alone tells us nothing.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=5000, n_features=8, n_informative=4, n_redundant=2,
                           weights=[0.95, 0.05], class_sep=1.5, flip_y=0.01, random_state=42)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train, X_val, X_test = (scaler.transform(a) for a in (X_train, X_val, X_test))

print(f"positives: train {y_train.mean():.1%}  val {y_val.mean():.1%}  test {y_test.mean():.1%}")


def report(name, y_true, y_pred):
    print(f"  {name:<32} acc {accuracy_score(y_true, y_pred):.3f}  "
          f"precision {precision_score(y_true, y_pred, zero_division=0):.3f}  "
          f"recall {recall_score(y_true, y_pred):.3f}  f1 {f1_score(y_true, y_pred):.3f}")


model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
p_val = model.predict_proba(X_val)[:, 1]
p_test = model.predict_proba(X_test)[:, 1]

print("\nValidation set")
report("always predict 0", y_val, np.zeros_like(y_val))
report("logistic regression, threshold 0.5", y_val, (p_val >= 0.5).astype(int))

# Sweep the threshold on validation and keep the one with the best F1
thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
f1s = [f1_score(y_val, (p_val >= t).astype(int)) for t in thresholds]
best_t = thresholds[int(np.argmax(f1s))]
print(f"\n  best threshold on validation (by F1): {best_t}")

print("\nTest set (looked at once)")
report("always predict 0", y_test, np.zeros_like(y_test))
report("threshold 0.5", y_test, (p_test >= 0.5).astype(int))
report(f"threshold {best_t} (chosen on validation)", y_test, (p_test >= best_t).astype(int))

caught_05 = int(((p_test >= 0.5) & (y_test == 1)).sum())
caught_best = int(((p_test >= best_t) & (y_test == 1)).sum())
print(f"\n  positives in test: {int(y_test.sum())}   caught at 0.5: {caught_05}   caught at {best_t}: {caught_best}")

# Precision and recall as the threshold moves
prec = [precision_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in thresholds]
rec = [recall_score(y_val, (p_val >= t).astype(int)) for t in thresholds]
plt.figure(figsize=(7, 4))
plt.plot(thresholds, prec, marker="o", label="precision")
plt.plot(thresholds, rec, marker="o", label="recall")
plt.axvline(0.5, color="gray", ls="--", label="default 0.5")
plt.axvline(best_t, color="tab:orange", ls="--", label=f"best F1 ({best_t})")
plt.xlabel("decision threshold"); plt.ylabel("score (validation)")
plt.title("Moving the threshold trades precision for recall")
plt.legend(); plt.tight_layout(); plt.savefig("threshold_tradeoff.png", dpi=120)
print("saved threshold_tradeoff.png")
