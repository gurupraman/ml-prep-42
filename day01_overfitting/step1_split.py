"""Day 1, step 1: load Iris and split it into train / validation / test."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np

X, y = load_iris(return_X_y=True)
print("Full data:", X.shape, "labels:", np.bincount(y))

# First cut: hold out 20% as the test set. We won't touch it until the very end.
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
# Second cut: split the remaining 80% into train (60% of total) and validation (20% of total).
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

for name, labels in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(f"{name:5s} size={len(labels):3d}  class counts={np.bincount(labels)}")
