"""Day 8, step 2: check hand-written backprop against numerical gradients.

For every weight w, the numerical gradient is (L(w + eps) - L(w - eps)) / (2 * eps).
If backprop is right, the two agree closely. The usual measure is the relative error
|g_backprop - g_numeric| / (|g_backprop| + |g_numeric|): below about 1e-7 is correct,
above about 1e-3 means a bug.

Also shows what a typical bug looks like: forgetting the activation derivative.
"""
import numpy as np

from mlp import MLP


def numeric_grads(net, X, y, eps=1e-5):
    grads = []
    for P in net.W + net.b:
        g = np.zeros_like(P)
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + eps
            up = net.loss(X, y)
            P[idx] = old - eps
            down = net.loss(X, y)
            P[idx] = old
            g[idx] = (up - down) / (2 * eps)
        grads.append(g)
    return grads


def rel_error(a, b):
    a, b = np.concatenate([x.ravel() for x in a]), np.concatenate([x.ravel() for x in b])
    return np.max(np.abs(a - b) / np.maximum(1e-12, np.abs(a) + np.abs(b)))


rng = np.random.default_rng(0)
X = rng.normal(size=(20, 3))
y = rng.integers(0, 2, size=20)

for act in ("tanh", "sigmoid", "relu"):
    net = MLP([3, 5, 4, 1], activation=act, seed=1)
    gW, gb = net.backward(X, y)
    err = rel_error(gW + gb, numeric_grads(net, X, y))
    n_params = sum(p.size for p in net.W + net.b)
    print(f"{act:<8} network 3-5-4-1 ({n_params} parameters): max relative error {err:.1e}")

# A deliberate bug: skip the activation derivative in the backward pass
net = MLP([3, 5, 4, 1], activation="tanh", seed=1)
net.dact = lambda z, a: np.ones_like(z)
gW, gb = net.backward(X, y)
print(f"\nBug (activation derivative left out): max relative error {rel_error(gW + gb, numeric_grads(net, X, y)):.1e}")
