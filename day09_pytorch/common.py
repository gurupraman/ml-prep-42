"""Shared pieces for Day 9: the moons data and a small PyTorch network."""
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn


def moons_tensors():
    """Same data and 60/20/20 split as Day 8 step 3, scaled on train only."""
    X, y = make_moons(n_samples=1000, noise=0.25, random_state=0)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=0)
    sc = StandardScaler().fit(X_tr)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    return [(t(sc.transform(a)), t(b)) for a, b in ((X_tr, y_tr), (X_val, y_val), (X_te, y_te))]


class Net(nn.Module):
    """2 -> 16 -> 16 -> 1 with ReLU. Outputs a logit; the loss applies the sigmoid."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return ((model(X) > 0).float() == y).float().mean().item()
