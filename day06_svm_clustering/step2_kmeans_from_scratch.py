"""Day 6, step 2: K-Means (Lloyd's algorithm) from scratch, checked against scikit-learn.

Repeat until nothing changes:
  1. assign every point to its nearest centroid
  2. move each centroid to the mean of the points assigned to it
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

X, _ = make_blobs(n_samples=1000, centers=4, cluster_std=1.2, random_state=42)


def kmeans(X, k, seed, max_iter=100):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), k, replace=False)]           # start from k random points
    for it in range(max_iter):
        d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)                                   # step 1: nearest centroid
        new = np.array([X[labels == j].mean(axis=0) for j in range(k)])   # step 2: move to the mean
        if np.allclose(new, centroids):
            break
        centroids = new
    inertia = ((X - centroids[labels]) ** 2).sum()
    return labels, centroids, inertia, it + 1


# Random starts can land in a bad local minimum, so try 10 and keep the lowest inertia (sklearn's n_init does the same)
runs = [kmeans(X, 4, seed) for seed in range(10)]
labels, centroids, inertia, iters = min(runs, key=lambda r: r[2])
print("inertia of each random start:", [round(r[2]) for r in runs])
print(f"best: inertia {inertia:.1f}, converged in {iters} iterations")

sk = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
print(f"sklearn inertia: {sk.inertia_:.1f}")
print(f"agreement with sklearn's clusters (ARI): {adjusted_rand_score(labels, sk.labels_):.3f}")
