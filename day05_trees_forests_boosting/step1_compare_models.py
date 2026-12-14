"""Day 5, step 1: one decision tree vs a random forest vs gradient boosting.

Each model is trained on 20 different random train/test splits of the same data.
The mean shows how good a model is; the spread shows how much it depends on
which rows it happened to see (its variance).
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)

models = {
    "Decision tree (no depth limit)": lambda s: DecisionTreeClassifier(random_state=s),
    "Random forest (300 trees)": lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1),
    "Gradient boosting (300 trees)": lambda s: GradientBoostingClassifier(n_estimators=300, random_state=s),
}

results = {name: [] for name in models}
for seed in range(20):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    for name, make in models.items():
        results[name].append(make(seed).fit(X_tr, y_tr).score(X_te, y_te))

print(f"{'model':<32}{'mean':>8}{'std':>8}{'worst':>8}{'best':>8}")
for name, accs in results.items():
    a = np.array(accs)
    print(f"{name:<32}{a.mean():>8.3f}{a.std():>8.3f}{a.min():>8.3f}{a.max():>8.3f}")
