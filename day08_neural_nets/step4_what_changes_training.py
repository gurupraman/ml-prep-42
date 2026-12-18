"""Day 8, step 4: activation functions, depth and learning rate.

Same moons data and scaling as step 3.
  A. Vanishing gradients: an 8-hidden-layer network (16 neurons each). Compare the size
     of the gradient reaching the first layer vs the last layer, at initialisation,
     for sigmoid, tanh and ReLU. Then train each for 100 epochs.
  B. Learning rate sweep for the 2-16-16-1 ReLU network from step 3.
"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlp import MLP

X, y = make_moons(n_samples=1000, noise=0.25, random_state=0)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
X_val, _, y_val, _ = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=0)
sc = StandardScaler().fit(X_tr)
X_tr, X_val = sc.transform(X_tr), sc.transform(X_val)

print("A. Deep network: 8 hidden layers of 16 neurons")
print(f"{'Activation':<10}{'grad, first layer':>19}{'grad, last hidden':>19}{'ratio':>9}{'val acc, 100 epochs':>21}")
deep = [2] + [16] * 8 + [1]
for act in ("sigmoid", "tanh", "relu"):
    ratios, accs, firsts, lasts = [], [], [], []
    for seed in range(5):
        net = MLP(deep, activation=act, seed=seed)
        gW, _ = net.backward(X_tr, y_tr)
        first, last = np.linalg.norm(gW[0]), np.linalg.norm(gW[-2])
        firsts.append(first); lasts.append(last); ratios.append(first / last)
        net.fit(X_tr, y_tr, epochs=100, lr=0.1, batch=32, seed=seed)
        accs.append(net.score(X_val, y_val))
    print(f"{act:<10}{np.median(firsts):>19.1e}{np.median(lasts):>19.1e}{np.median(ratios):>9.1e}"
          f"{np.mean(accs):>15.3f} ({min(accs):.2f}-{max(accs):.2f})")
print("  (medians over 5 random starts; val accuracy is the mean, with min-max)")

print("\nB. Learning rate, 2-16-16-1 ReLU network, 300 epochs")
print(f"{'lr':>7}{'final train loss':>18}{'val acc':>9}")
for lr in (0.001, 0.01, 0.1, 1.0, 5.0):
    with np.errstate(all="ignore"):
        net = MLP([2, 16, 16, 1], activation="relu", seed=0).fit(X_tr, y_tr, epochs=300, lr=lr, batch=32)
        loss = net.loss(X_tr, y_tr)
    print(f"{lr:>7}{loss:>18.3f}{net.score(X_val, y_val):>9.3f}")
