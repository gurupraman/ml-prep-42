"""Day 6, step 4: K-Means vs DBSCAN on two interlocking half-moons (the Day 1 dataset, less noise).

K-Means assumes round clusters of similar size, so it cuts the moons with a straight
line. DBSCAN grows clusters from dense regions and follows any shape. It also marks
isolated points as noise instead of forcing them into a cluster.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=600, noise=0.06, random_state=42)
X = StandardScaler().fit_transform(X)

km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
db = DBSCAN(eps=0.3, min_samples=5).fit_predict(X)

print(f"K-Means  ARI vs true moons: {adjusted_rand_score(y, km):.3f}")
print(f"DBSCAN   ARI vs true moons: {adjusted_rand_score(y, db):.3f}   clusters found: {len(set(db) - {-1})}   "
      f"points marked noise: {(db == -1).sum()}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, lab, title in zip(ax, [km, db], ["K-Means (k=2)", "DBSCAN (eps=0.3)"]):
    a.scatter(X[:, 0], X[:, 1], c=lab, cmap="coolwarm", s=10)
    a.set_title(f"{title}: ARI {adjusted_rand_score(y, lab):.2f}"); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig("kmeans_vs_dbscan.png", dpi=120)
print("saved kmeans_vs_dbscan.png")
