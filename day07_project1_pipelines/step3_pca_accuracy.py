"""Day 7, step 3: how many PCA components does a classifier actually need?

Pipeline: StandardScaler -> PCA(k) -> LogisticRegression, scored with 5-fold
cross-validation on the digits data for k from 2 to 64. PCA is inside the pipeline,
so it is fit on the training folds only (the lesson from step 1).
k=2 is included to show why 2D PCA plots are for looking at data, not for modelling.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

ks = [2, 5, 10, 15, 20, 30, 40, 64]
scores, times = [], []
print(" k   CV accuracy   fit+score time")
for k in ks:
    pipe = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=0),
                         LogisticRegression(max_iter=5000))
    t0 = time.perf_counter()
    s = cross_val_score(pipe, X, y, cv=cv)
    times.append(time.perf_counter() - t0)
    scores.append(s.mean())
    print(f"{k:>2}   {s.mean():.3f} ± {s.std():.3f}   {times[-1]:.2f}s")

best = scores[-1]
smallest = next(k for k, s in zip(ks, scores) if s >= best - 0.01)
print(f"\nAll 64 features: {best:.3f}. Smallest k within 1 point of that: {smallest}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ks, scores, "o-", color="#e2580a")
ax.axhline(best, ls="--", color="grey", lw=1)
ax.set_xlabel("PCA components kept")
ax.set_ylabel("5-fold CV accuracy")
ax.set_title("Digits: accuracy vs PCA components")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("pca_accuracy.png", dpi=120)
print("Saved pca_accuracy.png")
