"""Day 3, step 1: logistic regression trained with gradient descent, in plain NumPy.

Same idea as Day 2, with two changes: the output goes through a sigmoid so it is a
probability between 0 and 1, and the loss is log loss instead of mean squared error.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=1000, n_features=4, n_informative=3,
                           n_redundant=0, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(X, y, lr=0.5, epochs=3000):
    n, d = X.shape
    w, b, losses = np.zeros(d), 0.0, []
    for _ in range(epochs):
        p = sigmoid(X @ w + b)          # predicted probability of class 1
        error = p - y
        w -= lr * (X.T @ error) / n     # gradient of log loss: same shape as Day 2, no factor 2
        b -= lr * error.mean()
        losses.append(log_loss(y, sigmoid(X @ w + b)))
    return w, b, losses


w, b, losses = fit(X_train, y_train)
sk = LogisticRegression(C=np.inf, max_iter=5000).fit(X_train, y_train)

acc_mine = np.mean((sigmoid(X_test @ w + b) >= 0.5) == y_test)
acc_sk = sk.score(X_test, y_test)

print("my weights     :", w.round(3), " bias:", round(b, 3))
print("sklearn weights:", sk.coef_[0].round(3), " bias:", round(sk.intercept_[0], 3))
print(f"log loss: epoch 1 {losses[0]:.3f} -> epoch {len(losses)} {losses[-1]:.3f}")
print(f"test accuracy: mine {acc_mine:.3f}   sklearn {acc_sk:.3f}")

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(losses) + 1), losses)
plt.xlabel("epoch"); plt.ylabel("log loss"); plt.title("Logistic regression: log loss while training")
plt.tight_layout(); plt.savefig("log_loss.png", dpi=120)
print("saved log_loss.png")
