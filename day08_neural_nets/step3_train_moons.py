"""Day 8, step 3: train my NumPy network on make_moons and compare.

Data: 1,000 points, noise 0.25, split 60/20/20, scaled with a StandardScaler fit on
the training rows only. Models: logistic regression (a straight line), my 2-16-16-1
ReLU network, and scikit-learn's MLPClassifier with the same shape.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from mlp import MLP

X, y = make_moons(n_samples=1000, noise=0.25, random_state=0)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=0)
sc = StandardScaler().fit(X_tr)
X_tr, X_val, X_te = sc.transform(X_tr), sc.transform(X_val), sc.transform(X_te)

logreg = LogisticRegression().fit(X_tr, y_tr)
mine = MLP([2, 16, 16, 1], activation="relu", seed=0).fit(
    X_tr, y_tr, epochs=300, lr=0.1, batch=32, X_val=X_val, y_val=y_val)
sk = MLPClassifier(hidden_layer_sizes=(16, 16), activation="relu", solver="sgd", learning_rate_init=0.1,
                   batch_size=32, max_iter=300, random_state=0).fit(X_tr, y_tr)

h = np.array(mine.history)
print(f"My network: loss {h[0, 0]:.3f} after epoch 1 -> {h[-1, 0]:.3f} after epoch 300; "
      f"best val accuracy {h[:, 1].max():.3f} at epoch {h[:, 1].argmax() + 1}")
n_params = sum(p.size for p in mine.W + mine.b)
print(f"Parameters: {n_params}\n")
print(f"{'Model':<34}{'Train':>7}{'Val':>7}{'Test':>7}")
for name, m in (("Logistic regression", logreg), ("My NumPy MLP 2-16-16-1", mine), ("sklearn MLPClassifier (16,16)", sk)):
    print(f"{name:<34}{m.score(X_tr, y_tr):>7.3f}{m.score(X_val, y_val):>7.3f}{m.score(X_te, y_te):>7.3f}")
agree = (mine.predict(X_te) == sk.predict(X_te)).mean()
print(f"\nMy network and sklearn's agree on {agree:.1%} of test points")

xx, yy = np.meshgrid(np.linspace(-2.6, 2.6, 300), np.linspace(-2.6, 2.6, 300))
grid = np.c_[xx.ravel(), yy.ravel()]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, (title, probs) in zip(axes, [
        (f"Logistic regression, test {logreg.score(X_te, y_te):.3f}", logreg.predict_proba(grid)[:, 1]),
        (f"My NumPy MLP, test {mine.score(X_te, y_te):.3f}", mine.forward(grid)[0])]):
    ax.contourf(xx, yy, probs.reshape(xx.shape), levels=20, cmap="RdBu_r", alpha=0.6)
    ax.contour(xx, yy, probs.reshape(xx.shape), levels=[0.5], colors="k", linewidths=1.5)
    ax.scatter(X_te[:, 0], X_te[:, 1], c=y_te, cmap="RdBu_r", edgecolor="k", s=18)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig("moons_boundary.png", dpi=120)
print("Saved moons_boundary.png")
