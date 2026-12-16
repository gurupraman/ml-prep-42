"""Day 7, step 1: 'perfect' accuracy on pure noise, caused by selecting features before cross-validation.

The data is random: 100 rows, 10,000 random features, random 0/1 labels. No model can
beat about 50% on new data, because there is nothing to learn.

Wrong way: pick the 20 features most correlated with the labels using ALL rows, then
cross-validate a model on those 20. The selection step has already seen the validation
rows, so the score is badly inflated.

Right way: put feature selection inside a Pipeline, so it is re-fit on the training
folds only, every fold. The score falls back to coin-flip level.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 10_000))
y = rng.integers(0, 2, size=100)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
print(f"Data: {X.shape[0]} rows, {X.shape[1]:,} random features, labels {np.bincount(y).tolist()}")

# Wrong: selection sees every row, including the ones later used for validation
X_selected = SelectKBest(f_classif, k=20).fit_transform(X, y)
wrong = cross_val_score(LogisticRegression(max_iter=1000), X_selected, y, cv=cv)

# Right: selection is part of the model, fit inside each training fold
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
right = cross_val_score(pipe, X, y, cv=cv)

print(f"\nSelect then cross-validate (leaky):  {wrong.mean():.3f}  folds {np.round(wrong, 2).tolist()}")
print(f"Pipeline, selection inside each fold: {right.mean():.3f}  folds {np.round(right, 2).tolist()}")

# Repeat over 20 random datasets so one lucky seed can't explain it
leaky, honest = [], []
for seed in range(20):
    r = np.random.default_rng(seed + 100)
    Xs, ys = r.normal(size=(100, 10_000)), r.integers(0, 2, size=100)
    Xk = SelectKBest(f_classif, k=20).fit_transform(Xs, ys)
    leaky.append(cross_val_score(LogisticRegression(max_iter=1000), Xk, ys, cv=cv).mean())
    honest.append(cross_val_score(pipe, Xs, ys, cv=cv).mean())
print(f"\nOver 20 random datasets: leaky mean {np.mean(leaky):.3f} (min {np.min(leaky):.2f}), "
      f"pipeline mean {np.mean(honest):.3f} (min {np.min(honest):.2f}, max {np.max(honest):.2f})")

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(range(1, 21), leaky, color="#e2580a", label="select features, then CV (leaky)")
ax.scatter(range(1, 21), honest, color="#333333", label="Pipeline: select inside each fold")
ax.axhline(0.5, ls="--", color="grey", lw=1)
ax.set_ylim(0.3, 1.0)
ax.set_xlabel("random dataset")
ax.set_ylabel("5-fold CV accuracy")
ax.set_title("Pure noise, random labels: the true accuracy is 50%")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("leakage_on_noise.png", dpi=120)
print("Saved leakage_on_noise.png")
