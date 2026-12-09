"""Day 2, step 2: what the learning rate does.

Same data and same model as step 1. Only the step size changes.
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
n = 500
X = rng.normal(size=(n, 3))
y = X @ np.array([4.0, -3.0, 2.0]) + 7.0 + rng.normal(scale=1.0, size=n)


def run(lr, epochs=100):
    w, b, losses = np.zeros(3), 0.0, []
    for _ in range(epochs):
        error = X @ w + b - y
        w -= lr * (2 / n) * (X.T @ error)
        b -= lr * (2 / n) * error.sum()
        losses.append(np.mean((X @ w + b - y) ** 2))
        if not np.isfinite(losses[-1]) or losses[-1] > 1e6:
            break
    return losses


plt.figure(figsize=(7, 4))
for lr in [0.001, 0.01, 0.1, 1.1]:
    losses = run(lr)
    status = "diverged" if losses[-1] > 1e3 else f"final MSE {losses[-1]:.3f}"
    print(f"lr={lr:<6} epochs run={len(losses):<4} {status}")
    plt.plot(range(1, len(losses) + 1), losses, label=f"lr = {lr}")

plt.yscale("log")
plt.ylim(0.5, 1e4)
plt.xlabel("epoch")
plt.ylabel("MSE (log scale)")
plt.title("Learning rate: too small, about right, too big")
plt.legend()
plt.tight_layout()
plt.savefig("learning_rates.png", dpi=120)
print("saved learning_rates.png")
