"""Day 7, step 4: a small end-to-end project using every model from Days 1-6.

Data: the breast cancer dataset (569 tumours, 30 features, 37% malignant).
Process, following the project checklist in Hands-On ML Appendix B:
  1. hold out a 20% test set once, stratified, and don't look at it
  2. put every model in a Pipeline, with scaling where the model needs it
  3. compare with repeated stratified 5-fold CV on the training set (5 x 5 = 25 scores)
  4. pick a model, then score it once on the test set
Metric: ROC-AUC, plus recall for malignant tumours at the default threshold.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()
X, y = data.data, 1 - data.target  # make malignant = 1, the class we care about
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(f"Train {len(X_tr)}, test {len(X_te)} (held out), malignant rate {y.mean():.1%}")

models = {
    "Decision tree (Day 1)": DecisionTreeClassifier(max_depth=4, random_state=0),
    "Logistic regression (Day 3)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "Naive Bayes (Day 4)": GaussianNB(),
    "KNN, k=7 (Day 4)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "Random forest (Day 5)": RandomForestClassifier(n_estimators=300, random_state=0),
    "Gradient boosting (Day 5)": GradientBoostingClassifier(random_state=0),
    "SVM, RBF kernel (Day 6)": make_pipeline(StandardScaler(), SVC(random_state=0)),
}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
rows = []
for name, model in models.items():
    r = cross_validate(model, X_tr, y_tr, cv=cv, scoring=["roc_auc", "recall"])
    rows.append((name, r["test_roc_auc"].mean(), r["test_roc_auc"].std(), r["test_recall"].mean()))
rows.sort(key=lambda t: -t[1])

print("\nRepeated 5-fold CV on the training set (25 fits per model)")
print(f"{'Model':<30}{'ROC-AUC':>14}{'Recall':>9}")
for name, auc, sd, rec in rows:
    print(f"{name:<30}{auc:>8.3f} ± {sd:.3f}{rec:>8.3f}")

best_name = rows[0][0]
final = models[best_name].fit(X_tr, y_tr)
# SVC has no predict_proba by default; ROC-AUC only needs a ranking score
proba = final.predict_proba(X_te)[:, 1] if hasattr(final, "predict_proba") else final.decision_function(X_te)
pred = final.predict(X_te)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
print(f"\nPicked: {best_name}. Test set, scored once:")
print(f"  ROC-AUC {roc_auc_score(y_te, proba):.3f}, recall {recall_score(y_te, pred):.3f}")
print(f"  caught {tp} of {tp + fn} malignant, {fn} missed, {fp} false alarms")
