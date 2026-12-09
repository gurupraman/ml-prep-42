"""Day 2, step 3: my gradient descent vs scikit-learn's LinearRegression, Ridge and Lasso.

Part A: on the step 1 data, my version and LinearRegression should agree.
Part B: on data with 30 features where only 5 matter, plain linear regression
overfits. Ridge shrinks the weights and Lasso sets the useless ones to zero.
"""
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------- Part A: same answer as scikit-learn ----------
rng = np.random.default_rng(42)
n = 500
X = rng.normal(size=(n, 3))
y = X @ np.array([4.0, -3.0, 2.0]) + 7.0 + rng.normal(scale=1.0, size=n)

w, b = np.zeros(3), 0.0
for _ in range(200):
    error = X @ w + b - y
    w -= 0.1 * (2 / n) * (X.T @ error)
    b -= 0.1 * (2 / n) * error.sum()

sk = LinearRegression().fit(X, y)
print("Part A")
print("  my gradient descent:", w.round(3), round(b, 3))
print("  sklearn LinearReg  :", sk.coef_.round(3), round(sk.intercept_, 3))

# ---------- Part B: many features, few that matter ----------
X, y, true_coef = make_regression(
    n_samples=150, n_features=30, n_informative=5,
    noise=15.0, coef=True, random_state=42,
)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

scaler = StandardScaler().fit(X_train)          # fit on train only
X_train, X_val, X_test = (scaler.transform(a) for a in (X_train, X_val, X_test))

alphas = [0.01, 0.1, 1, 3, 10, 30, 100]


def best_alpha(model_cls):
    scores = {}
    for a in alphas:
        m = model_cls(alpha=a, max_iter=10_000).fit(X_train, y_train)
        scores[a] = mean_squared_error(y_val, m.predict(X_val))
    return min(scores, key=scores.get)


models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=best_alpha(Ridge)),
    "Lasso": Lasso(alpha=best_alpha(Lasso), max_iter=10_000),
}

print("\nPart B  (90 train / 30 val / 30 test, 30 features, 5 informative)")
print(f"  {'model':<17}{'alpha':>7}{'train MSE':>11}{'val MSE':>10}{'test MSE':>10}{'zero coefs':>12}")
for name, m in models.items():
    m.fit(X_train, y_train)
    alpha = getattr(m, "alpha", "-")
    tr = mean_squared_error(y_train, m.predict(X_train))
    va = mean_squared_error(y_val, m.predict(X_val))
    te = mean_squared_error(y_test, m.predict(X_test))
    zeros = int(np.sum(np.abs(m.coef_) < 1e-8))
    print(f"  {name:<17}{str(alpha):>7}{tr:>11.1f}{va:>10.1f}{te:>10.1f}{zeros:>12}")

print("\n  truly useful features:", int(np.sum(true_coef != 0)), "of 30")
lasso_kept = np.flatnonzero(models["Lasso"].coef_)
print("  features Lasso kept   :", lasso_kept.tolist())
print("  features that matter  :", np.flatnonzero(true_coef).tolist())

# Coefficient picture: plain regression spreads weight everywhere, Lasso keeps a few
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
idx = np.arange(30)
for ax, name in zip(axes, ["LinearRegression", "Lasso"]):
    coef = models[name].coef_
    colors = ["tab:orange" if true_coef[i] != 0 else "tab:gray" for i in idx]
    ax.bar(idx, coef, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("weight")
    ax.set_title(f"{name}: {int(np.sum(np.abs(coef) > 1e-8))} non-zero weights")
axes[-1].set_xlabel("feature index (orange = actually useful)")
plt.tight_layout()
plt.savefig("coefficients.png", dpi=120)
print("saved coefficients.png")
