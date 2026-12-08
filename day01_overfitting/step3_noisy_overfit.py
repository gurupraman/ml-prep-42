"""Day 1, step 3: on noisy data, deep trees memorise noise. Pick depth on validation, test once."""
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Two interleaving half-moons with heavy noise: classes overlap, so a perfect fit means memorising noise.
X, y = make_moons(n_samples=600, noise=0.35, random_state=42)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

depths = list(range(1, 16))
train_acc, val_acc = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    train_acc.append(accuracy_score(y_train, m.predict(X_train)))
    val_acc.append(accuracy_score(y_val, m.predict(X_val)))
    print(f"depth={d:2d}  train={train_acc[-1]:.3f}  val={val_acc[-1]:.3f}  gap={train_acc[-1]-val_acc[-1]:+.3f}")

best = depths[val_acc.index(max(val_acc))]
final = DecisionTreeClassifier(max_depth=best, random_state=42).fit(X_train, y_train)
deep = DecisionTreeClassifier(max_depth=None, random_state=42).fit(X_train, y_train)
print(f"\nChosen depth (by validation): {best}")
print(f"Test accuracy, chosen tree:   {accuracy_score(y_test, final.predict(X_test)):.3f}")
print(f"Test accuracy, unlimited tree: {accuracy_score(y_test, deep.predict(X_test)):.3f}  (depth {deep.get_depth()}, {deep.get_n_leaves()} leaves)")

plt.plot(depths, train_acc, marker="o", label="train")
plt.plot(depths, val_acc, marker="o", label="validation")
plt.axvline(best, ls="--", c="gray", label=f"best depth = {best}")
plt.xlabel("max_depth"); plt.ylabel("accuracy"); plt.title("Noisy moons: train keeps rising, validation falls")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("noisy_overfitting.png", dpi=120, bbox_inches="tight")
