"""Day 2, step 1: linear regression trained with gradient descent, in plain NumPy.

We make data where we know the true answer (y = 4*x1 - 3*x2 + 2*x3 + 7 + noise),
then check that gradient descent finds weights close to it.
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# 1. Data with a known answer
n = 500
true_w = np.array([4.0, -3.0, 2.0])
true_b = 7.0
X = rng.normal(size=(n, 3))                     # shape (500, 3)
y = X @ true_w + true_b + rng.normal(scale=1.0, size=n)


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


# 2. Gradient descent
def fit_gd(X, y, lr=0.1, epochs=200):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    losses = []
    for _ in range(epochs):
        y_pred = X @ w + b                      # predictions, shape (n,)
        error = y_pred - y
        grad_w = (2 / n) * (X.T @ error)        # dLoss/dw, shape (d,)
        grad_b = (2 / n) * error.sum()          # dLoss/db
        w -= lr * grad_w
        b -= lr * grad_b
        losses.append(mse(y, X @ w + b))
    return w, b, losses


w, b, losses = fit_gd(X, y, lr=0.1, epochs=200)

# 3. Closed-form answer (normal equation) for comparison
Xb = np.c_[np.ones(n), X]                       # add a column of 1s for the bias
theta = np.linalg.lstsq(Xb, y, rcond=None)[0]

print("true weights     :", true_w, " bias:", true_b)
print("gradient descent :", w.round(3), " bias:", round(b, 3))
print("normal equation  :", theta[1:].round(3), " bias:", round(theta[0], 3))
print(f"loss at epoch 1: {losses[0]:.2f}   epoch 200: {losses[-1]:.3f}")

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(losses) + 1), losses)
plt.yscale("log")
plt.xlabel("epoch")
plt.ylabel("MSE (log scale)")
plt.title("Gradient descent loss curve")
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=120)
print("saved loss_curve.png")
