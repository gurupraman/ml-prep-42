"""Day 1, step 2: train decision trees of increasing depth and watch for overfitting."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

X, y = load_iris(return_X_y=True)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

depths = list(range(1, 11))
train_acc, val_acc = [], []
for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=42)
    model.fit(X_train, y_train)                       # learn from training data only
    train_acc.append(accuracy_score(y_train, model.predict(X_train)))
    val_acc.append(accuracy_score(y_val, model.predict(X_val)))
    print(f"depth={d:2d}  train={train_acc[-1]:.3f}  val={val_acc[-1]:.3f}  leaves={model.get_n_leaves()}")

best_depth = depths[val_acc.index(max(val_acc))]       # pick the depth using validation, never test
print("\nBest depth on validation:", best_depth)

plt.plot(depths, train_acc, marker="o", label="train")
plt.plot(depths, val_acc, marker="o", label="validation")
plt.xlabel("max_depth"); plt.ylabel("accuracy"); plt.title("Decision tree on Iris: depth vs accuracy")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("depth_vs_accuracy.png", dpi=120, bbox_inches="tight")
