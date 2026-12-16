"""Day 7, step 2: PCA from scratch with NumPy's SVD, checked against scikit-learn.

Data: the digits dataset, 1,797 handwritten digits as 8x8 images (64 pixel features).
PCA steps:
  1. centre each feature (subtract its mean)
  2. SVD of the centred matrix: Xc = U S Vt; the rows of Vt are the principal directions
  3. variance explained by component i is S_i^2 / (n - 1)
  4. project: Z = Xc @ Vt[:k].T, and reconstruct: X_hat = Z @ Vt[:k] + mean
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA


class MyPCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var = S**2 / (len(X) - 1)
        self.components_ = Vt[: self.n_components]
        self.explained_variance_ratio_ = (var / var.sum())[: self.n_components]
        self.all_ratios_ = var / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_


X, y = load_digits(return_X_y=True)
print(f"Digits: {X.shape[0]} images, {X.shape[1]} pixel features")

mine = MyPCA(n_components=10).fit(X)
sk = PCA(n_components=10).fit(X)
print("\nVariance ratio of the first 5 components")
print("  mine   ", np.round(mine.explained_variance_ratio_[:5], 4))
print("  sklearn", np.round(sk.explained_variance_ratio_[:5], 4))
# Directions can come out with opposite signs; both are valid, so compare absolute values
same = np.allclose(np.abs(mine.components_), np.abs(sk.components_), atol=1e-6)
print(f"  same directions (up to sign): {same}")

cum = np.cumsum(mine.all_ratios_)
for target in (0.80, 0.90, 0.95, 0.99):
    k = int(np.searchsorted(cum, target) + 1)
    print(f"Components for {target:.0%} of the variance: {k} of 64")

print("\nReconstruction error (mean squared, pixel values 0-16)")
for k in (2, 10, 21, 29, 41):
    p = MyPCA(n_components=k).fit(X)
    err = np.mean((X - p.inverse_transform(p.transform(X))) ** 2)
    print(f"  k={k:<3} {err:6.2f}")
