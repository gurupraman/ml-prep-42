"""Day 4, step 3: KNN from scratch, and why it breaks without feature scaling.

KNN predicts the majority class among the k closest training rows. "Closest" is
Euclidean distance, so a feature measured in the hundreds (wine's proline) drowns
out features measured in tenths.
"""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

print("feature ranges in the training set (min to max):")
for name, col in zip(["alcohol", "malic_acid", "magnesium", "proline"], [0, 1, 4, 12]):
    print(f"  {name:<11} {X_train[:, col].min():8.2f} to {X_train[:, col].max():8.2f}")


def knn_predict(X_tr, y_tr, X_q, k):
    d = np.sqrt(((X_q[:, None, :] - X_tr[None, :, :]) ** 2).sum(axis=2))   # distances, shape (queries, train)
    nearest = np.argsort(d, axis=1)[:, :k]
    votes = y_tr[nearest]
    return np.array([np.bincount(v, minlength=3).argmax() for v in votes])


def best_k(X_tr, X_v):
    scores = {k: np.mean(knn_predict(X_tr, y_train, X_v, k) == y_val) for k in range(1, 22, 2)}
    return max(scores, key=scores.get), scores


scaler = StandardScaler().fit(X_train)
Xs_train, Xs_val, Xs_test = (scaler.transform(a) for a in (X_train, X_val, X_test))

k_raw, _ = best_k(X_train, X_val)
k_scaled, _ = best_k(Xs_train, Xs_val)

acc_raw = np.mean(knn_predict(X_train, y_train, X_test, k_raw) == y_test)
acc_scaled = np.mean(knn_predict(Xs_train, y_train, Xs_test, k_scaled) == y_test)
sk_scaled = KNeighborsClassifier(n_neighbors=k_scaled).fit(Xs_train, y_train).score(Xs_test, y_test)

print(f"\nraw features     best k={k_raw:<3} test accuracy {acc_raw:.3f}")
print(f"scaled features  best k={k_scaled:<3} test accuracy {acc_scaled:.3f}   (sklearn: {sk_scaled:.3f})")
print(f"test rows: {len(y_test)}")
