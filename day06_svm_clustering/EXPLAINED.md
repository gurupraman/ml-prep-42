# Day 6 explained: K-Means, DBSCAN and support vector machines

## The ideas

**K-Means** splits data into `k` clusters by alternating two steps until nothing moves: assign each point to its nearest centroid, then move each centroid to the mean of its points. It minimises **inertia**, the total squared distance from points to their centroid. Its assumptions: you know `k`, and clusters are roughly round and similar in size.

**K-Means always returns `k` clusters.** It has no way to say "there are no groups here". Whether the clusters are real has to be checked separately:

- **Silhouette score** (−1 to 1): for each point, how much closer it is to its own cluster than to the next nearest one. Higher means better-separated clusters.
- **Elbow curve:** inertia against `k`. Real clusters show a sharp bend at the true `k`; data with no structure gives a smooth curve.
- **A random reference:** compare the score on your data with the score K-Means gets on random uniform data of the same size and range. This is the idea behind the gap statistic.

**DBSCAN** grows clusters from dense regions. A point with at least `min_samples` neighbours within distance `eps` is a core point; clusters are chains of connected core points. Points in sparse areas are labelled noise (−1). It finds clusters of any shape and decides how many there are, but you have to choose `eps`.

**Support vector machines (SVM)** find the boundary with the widest margin between classes. Only the points nearest the boundary (the **support vectors**) decide where it goes.

**The kernel trick** lets an SVM draw curved boundaries. Mapping points into more dimensions (say, adding distance from the centre) can make them linearly separable there. A kernel computes the similarity in that bigger space directly, without building the new features. RBF (Gaussian) is the usual default.

**Adjusted Rand Index (ARI)** compares two clusterings, ignoring label names: 1.0 means identical groupings, 0 means no better than random.

## Step 1: `step1_kmeans_on_noise.py`

Two datasets of 1,000 points: uniform random noise over a square, and 4 real blobs. K-Means with `k=4` on both:

| Data | Cluster sizes | Silhouette |
| --- | --- | --- |
| Pure noise | 252, 247, 240, 261 | 0.416 |
| 4 real blobs | 251, 250, 250, 249 | 0.750 |

Both look like clean, balanced, four-cluster answers. The noise clusters are just the square cut into quarters.

**Elbow check** (inertia as a share of k=1):

| k | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Pure noise | 100% | 60.2% | 39.2% | 24.6% | 20.1% | 16.6% |
| 4 real blobs | 100% | 47.9% | 12.1% | 4.1% | 3.8% | 3.4% |

The blobs drop to 4.1% at k=4 and then flatten: a clear elbow. The noise keeps falling smoothly, because more clusters always fit uniform data a bit better.

**Random reference check:**

| Data | Silhouette on data | Silhouette on random reference | Gap |
| --- | --- | --- | --- |
| Pure noise | 0.416 | 0.409 | +0.007 |
| 4 real blobs | 0.750 | 0.405 | +0.345 |

A silhouette of 0.42 sounds respectable on its own. Against a random reference it is exactly what noise scores. That comparison is the reliable check.

I also tried a stability check (fit on two random halves, compare with ARI). It did not separate the two here: K-Means cuts a uniform square into the same quarters every time (ARI 0.87). Stability helps, but it can't prove clusters are real.

## Step 2: `step2_kmeans_from_scratch.py`

Lloyd's algorithm in about 15 lines of NumPy:

```python
d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
labels = d.argmin(axis=1)
new = np.array([X[labels == j].mean(axis=0) for j in range(k)])
```

Ten random starts on the 4 blobs gave inertias of 7,918, 2,798, 2,798, 2,798, 2,798, 2,798, 7,918, 7,918, 7,925 and 2,798. Four of the ten got stuck in a local minimum with 2.8x the error, typically one centroid between two blobs and two centroids in one blob. That is why scikit-learn runs `n_init` starts and keeps the best, and why it uses the smarter k-means++ starting points.

The best run converged in 4 iterations to inertia 2,798.0, the same as scikit-learn, with identical clusters (ARI 1.000).

## Step 3: `step3_svm_kernels.py`

1,000 points in two rings, one inside the other.

| Model | Test accuracy | Support vectors |
| --- | --- | --- |
| SVM, linear kernel | 60.8% | 750 |
| SVM, polynomial kernel (degree 2) | 100% | 23 |
| SVM, RBF kernel | 100% | 40 |
| Linear SVM plus a hand-made feature, x1² + x2² | 100% | n/a |

A straight line can't separate a ring from its centre, so the linear SVM is barely better than guessing, and every training point became a support vector. Adding the squared distance from the centre as a third feature turns the rings into two flat layers, which a plane separates perfectly. The polynomial and RBF kernels do the same thing implicitly.

## Step 4: `step4_kmeans_vs_dbscan.py`

600 points in two interlocking half-moons (the Day 1 shape with less noise), scaled first.

| Method | ARI vs the true moons |
| --- | --- |
| K-Means, k=2 | 0.466 |
| DBSCAN, eps=0.3 | 1.000 (2 clusters, 0 noise points) |

K-Means splits the moons with a straight line, because it can only make convex, roughly round clusters. DBSCAN follows the density and recovers both moons exactly. `kmeans_vs_dbscan.png` shows both.

## Interview questions this covers

1. **How do you choose k for K-Means?** Elbow curve, silhouette score, gap statistic against a random reference, and whether the clusters make sense for the business.
2. **Does K-Means prove there are clusters in the data?** No. It always returns k clusters. Compare against random reference data.
3. **Why does K-Means give different results on different runs?** Random initial centroids lead to different local minima. Use k-means++ and several starts (`n_init`).
4. **K-Means vs DBSCAN?** K-Means needs k and finds round clusters; DBSCAN needs eps, finds any shape, decides the number of clusters and flags outliers.
5. **What is the kernel trick?** Computing similarities in a higher-dimensional feature space without building those features, so a linear method can learn non-linear boundaries.
6. **What are support vectors?** The training points closest to the decision boundary; only they determine where it goes.
