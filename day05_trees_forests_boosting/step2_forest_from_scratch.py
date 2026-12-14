"""Day 5, step 2: a random forest built by hand from single decision trees.

Two ideas make a forest: each tree sees a bootstrap sample (rows drawn with
replacement), and each split only considers a random subset of features.
Averaging many such trees cancels out much of their individual noise.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
rng = np.random.default_rng(0)


def my_forest(n_trees):
    trees = []
    for i in range(n_trees):
        idx = rng.integers(0, len(X_tr), len(X_tr))                    # bootstrap sample
        tree = DecisionTreeClassifier(max_features="sqrt", random_state=i)  # random feature subset per split
        trees.append(tree.fit(X_tr[idx], y_tr[idx]))
    return trees


def predict(trees, X):
    votes = np.mean([t.predict_proba(X)[:, 1] for t in trees], axis=0)
    return (votes >= 0.5).astype(int)


single = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr).score(X_te, y_te)
print(f"single tree               test accuracy {single:.3f}")
for n in [1, 5, 25, 100, 300]:
    acc = np.mean(predict(my_forest(n), X_te) == y_te)
    print(f"my forest, {n:>3} trees       test accuracy {acc:.3f}")
sk = RandomForestClassifier(n_estimators=300, random_state=0).fit(X_tr, y_tr).score(X_te, y_te)
print(f"sklearn forest, 300 trees test accuracy {sk:.3f}")
