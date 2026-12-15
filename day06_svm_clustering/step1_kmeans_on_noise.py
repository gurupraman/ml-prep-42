"""Day 6, step 1: K-Means always finds the clusters you ask for, even in pure noise.

Two datasets of 1,000 points each:
  - noise: points spread uniformly over a square, no groups at all
  - blobs: 4 real groups
K-Means with k=4 returns 4 neat clusters for both. Three checks tell them apart:
silhouette score, the shape of the elbow curve, and how the silhouette compares with
what K-Means scores on random uniform data of the same size and range (a reference,
the idea behind the gap statistic).
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, silhouette_score

rng = np.random.default_rng(42)
noise = rng.uniform(-10, 10, size=(1000, 2))
blobs, _ = make_blobs(n_samples=1000, centers=4, cluster_std=1.2, random_state=42)
datasets = {"pure noise": noise, "4 real blobs": blobs}

print("K-Means with k=4")
for name, X in datasets.items():
    labels = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X)
    sizes = np.bincount(labels)
    print(f"  {name:<14} cluster sizes {sizes.tolist()}  silhouette {silhouette_score(X, labels):.3f}")

print("\nInertia (within-cluster sum of squares) by k, as % of k=1")
for name, X in datasets.items():
    inertia = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 9)]
    print(f"  {name:<14} " + "  ".join(f"k={k}:{v / inertia[0]:5.1%}" for k, v in zip(range(1, 9), inertia)))


def reference_silhouette(X, k=4, runs=5):
    """Silhouette K-Means gets on uniform random data in the same bounding box."""
    lo, hi = X.min(axis=0), X.max(axis=0)
    scores = []
    for r in range(runs):
        R = rng.uniform(lo, hi, size=X.shape)
        scores.append(silhouette_score(R, KMeans(n_clusters=k, n_init=10, random_state=r).fit_predict(R)))
    return np.mean(scores)


print("\nSilhouette vs a random reference (k=4)")
for name, X in datasets.items():
    real = silhouette_score(X, KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X))
    ref = reference_silhouette(X)
    print(f"  {name:<14} data {real:.3f}   random reference {ref:.3f}   gap {real - ref:+.3f}")
