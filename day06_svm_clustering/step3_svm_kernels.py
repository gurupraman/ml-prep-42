"""Day 6, step 3: the kernel trick. Two rings of points, one inside the other.

No straight line separates an inner ring from an outer ring, so a linear SVM can't
do better than guessing. An RBF kernel lets the SVM draw a curved boundary without
ever computing new features explicitly.
"""
import numpy as np
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_circles(n_samples=1000, factor=0.4, noise=0.08, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

for kernel in ["linear", "poly", "rbf"]:
    model = SVC(kernel=kernel, degree=2, C=1.0).fit(X_tr, y_tr)
    print(f"{kernel:<7} kernel  test accuracy {model.score(X_te, y_te):.3f}   support vectors {model.n_support_.sum()}")

# The same idea by hand: add one feature, x1^2 + x2^2 (distance from the centre squared),
# and a plain linear SVM separates the rings
X_tr2 = np.column_stack([X_tr, (X_tr ** 2).sum(axis=1)])
X_te2 = np.column_stack([X_te, (X_te ** 2).sum(axis=1)])
print(f"linear SVM + hand-made radius feature  test accuracy {SVC(kernel='linear').fit(X_tr2, y_tr).score(X_te2, y_te):.3f}")
