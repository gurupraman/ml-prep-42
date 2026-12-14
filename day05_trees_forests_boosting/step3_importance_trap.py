"""Day 5, step 3: a random forest says a column of random numbers is its most important feature.

A churn-style dataset where the real signals are coarse: contract type (3 values),
a few yes/no flags and a plan type (4 values). One extra column is pure random noise.

scikit-learn's default feature_importances_ (impurity, or MDI) is measured on the
training data. Fully grown trees keep splitting until they fit every training row,
and a continuous random column offers thousands of split points to do that with,
so the noise collects importance it doesn't deserve.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 5000
contract = rng.integers(0, 3, n)      # 0 = month-to-month, 1 = one year, 2 = two year
support = rng.integers(0, 2, n)       # has tech support
auto_pay = rng.integers(0, 2, n)
senior = rng.integers(0, 2, n)
plan = rng.integers(0, 4, n)
noise = rng.normal(size=n)            # unrelated to churn

logit = -1.0 + 2.0 * (contract == 0) - 1.2 * support - 1.0 * auto_pay + 0.8 * senior + 0.6 * (plan == 3)
churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

X = np.column_stack([contract, support, auto_pay, senior, plan, noise])
names = ["contract", "tech_support", "auto_pay", "senior", "plan", "RANDOM NOISE"]
X_tr, X_te, y_tr, y_te = train_test_split(X, churn, test_size=0.25, stratify=churn, random_state=0)
print(f"rows: {n}, churn rate: {churn.mean():.1%}\n")


def report(label, rf):
    mdi = rf.feature_importances_
    perm = permutation_importance(rf, X_te, y_te, n_repeats=30, random_state=0, n_jobs=-1).importances_mean
    print(f"{label}: train acc {rf.score(X_tr, y_tr):.3f}, test acc {rf.score(X_te, y_te):.3f}")
    print(f"  {'feature':<14}{'impurity (train)':>18}{'permutation (test)':>21}")
    for i in np.argsort(-mdi):
        print(f"  {names[i]:<14}{mdi[i]:>18.3f}{perm[i]:>21.3f}")
    print()
    return mdi, perm


default = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
mdi_d, perm_d = report("Default forest (trees grown to purity)", default)

regular = RandomForestClassifier(n_estimators=300, min_samples_leaf=50, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
mdi_r, perm_r = report("Forest with min_samples_leaf=50", regular)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
colors = ["tab:orange" if nm == "RANDOM NOISE" else "tab:gray" for nm in names]
for a, vals, title in zip(ax, [mdi_d, mdi_r, perm_r],
                          ["Default forest: impurity importance", "min_samples_leaf=50: impurity", "min_samples_leaf=50: permutation (test)"]):
    a.barh(names, vals, color=colors); a.set_title(title, fontsize=10); a.invert_yaxis()
plt.tight_layout(); plt.savefig("importance_trap.png", dpi=120)
print("saved importance_trap.png")
