"""A small fully connected neural network in NumPy, for binary classification.

Layers: input -> hidden layers (ReLU, tanh or sigmoid) -> 1 output with sigmoid.
Loss: binary cross-entropy (log loss), averaged over the batch.
Training: mini-batch gradient descent. Backpropagation is written out by hand.
"""
import numpy as np

ACTS = {
    "relu": (lambda z: np.maximum(0, z), lambda z, a: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z, a: 1 - a**2),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z, a: a * (1 - a)),
}


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class MLP:
    def __init__(self, sizes, activation="relu", seed=0):
        """sizes like [2, 16, 16, 1]. He init for ReLU, Xavier-style for tanh/sigmoid."""
        rng = np.random.default_rng(seed)
        self.act, self.dact = ACTS[activation]
        gain = 2.0 if activation == "relu" else 1.0
        self.W = [rng.normal(0, np.sqrt(gain / m), (m, n)) for m, n in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(n) for n in sizes[1:]]

    def forward(self, X):
        """Returns output probabilities and a cache of (z, a) for every layer."""
        a, cache = X, [(None, X)]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            a = sigmoid(z) if i == len(self.W) - 1 else self.act(z)
            cache.append((z, a))
        return a.ravel(), cache

    def loss(self, X, y):
        p, _ = self.forward(X)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def backward(self, X, y):
        """Gradients of the mean log loss for every W and b."""
        p, cache = self.forward(X)
        n = len(y)
        delta = (p - y)[:, None] / n           # dLoss/dz at the output (sigmoid + log loss)
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            a_prev = cache[i][1]
            gW[i] = a_prev.T @ delta
            gb[i] = delta.sum(0)
            if i > 0:
                z_prev, a_prev = cache[i]
                delta = (delta @ self.W[i].T) * self.dact(z_prev, a_prev)
        return gW, gb

    def fit(self, X, y, epochs=300, lr=0.1, batch=32, seed=0, X_val=None, y_val=None):
        rng = np.random.default_rng(seed)
        self.history = []
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                j = idx[s : s + batch]
                gW, gb = self.backward(X[j], y[j])
                for k in range(len(self.W)):
                    self.W[k] -= lr * gW[k]
                    self.b[k] -= lr * gb[k]
            row = [self.loss(X, y)]
            if X_val is not None:
                row.append(self.score(X_val, y_val))
            self.history.append(row)
        return self

    def predict(self, X):
        return (self.forward(X)[0] >= 0.5).astype(int)

    def score(self, X, y):
        return (self.predict(X) == y).mean()
