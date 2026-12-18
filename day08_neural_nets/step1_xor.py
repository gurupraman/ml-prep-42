"""Day 8, step 1: XOR, the problem a straight line can't solve.

XOR: output 1 when exactly one input is 1. The corners (0,0) and (1,1) are class 0,
(0,1) and (1,0) are class 1. No straight line separates them, so logistic regression
can't get all four. A network with one small hidden layer can: the hidden layer maps
the points into a new space where a line works.

The smallest network that can solve it, 2 hidden neurons, often gets stuck depending
on the random starting weights. Measured here over 50 starts for widths 2, 3, 4 and 8.
Then a noisy version: 400 points scattered around the four corners.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0])
sig = lambda z: 1 / (1 + np.exp(-z))


def train_xor(hidden, seed, epochs=5000, lr=1.0):
    """2-hidden-1 network, tanh hidden layer, sigmoid output, full-batch gradient descent."""
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1, (2, hidden)), np.zeros(hidden)
    W2, b2 = rng.normal(0, 1, (hidden, 1)), np.zeros(1)
    for _ in range(epochs):
        h = np.tanh(X @ W1 + b1)
        p = sig(h @ W2 + b2).ravel()
        d_out = (p - y)[:, None] / len(y)          # log loss gradient at the output logit
        dW2, db2 = h.T @ d_out, d_out.sum(0)
        d_h = (d_out @ W2.T) * (1 - h**2)          # back through tanh
        dW1, db1 = X.T @ d_h, d_h.sum(0)
        for P, G in ((W1, dW1), (b1, db1), (W2, dW2), (b2, db2)):
            P -= lr * G
    h = np.tanh(X @ W1 + b1)
    return sig(h @ W2 + b2).ravel(), h


lr_model = LogisticRegression().fit(X, y)
print("Logistic regression on the 4 XOR points")
print(f"  predictions {lr_model.predict(X).tolist()}, truth {y.tolist()}, accuracy {lr_model.score(X, y):.2f}")

print("\nNetworks with one hidden layer, 50 random starts each (my NumPy code)")
for hidden in (2, 3, 4, 8):
    solved = sum(((train_xor(hidden, s)[0] > 0.5) == y).all() for s in range(50))
    print(f"  {hidden} hidden neurons: solved XOR in {solved} of 50 starts")

# Show one 2-neuron run that worked, and what its hidden layer did
seed = next(s for s in range(50) if ((train_xor(2, s)[0] > 0.5) == y).all())
p, h = train_xor(2, seed)
print(f"\nA 2-neuron run that worked (seed {seed}): probabilities {np.round(p, 3).tolist()}")
print("  hidden layer output per corner; in this new space a straight line separates the classes:")
for xi, hi, yi in zip(X.astype(int).tolist(), np.round(h, 2).tolist(), y):
    print(f"    {xi} (class {yi}) -> {hi}")

r = np.random.default_rng(0)
corners = r.integers(0, 2, size=(400, 2))
Xn = corners + r.normal(0, 0.15, size=(400, 2))
yn = corners[:, 0] ^ corners[:, 1]
Xtr, Xte, ytr, yte = Xn[:300], Xn[300:], yn[:300], yn[300:]
print("\nNoisy XOR, 300 train / 100 test")
print(f"  logistic regression:             {LogisticRegression().fit(Xtr, ytr).score(Xte, yte):.2f}")
mlp = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh", solver="lbfgs", random_state=0, max_iter=2000)
print(f"  MLP, 4 hidden neurons (sklearn): {mlp.fit(Xtr, ytr).score(Xte, yte):.2f}")
