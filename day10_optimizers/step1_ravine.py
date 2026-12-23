"""Day 10, step 1: four optimizers on a long, narrow valley.

Loss: f(x, y) = 0.5 * (x^2 + 100 * y^2). The minimum is at (0, 0), but the valley is
100 times steeper across (y) than along (x). This "ill-conditioning" is what makes
real loss surfaces hard for plain gradient descent.

Each optimizer starts at (-10, 1). For each one, try a grid of learning rates and
report the best: the fewest steps to get the loss below 1e-6 (max 5,000 steps).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from optimizers import SGD, Adam, Momentum, RMSProp

f = lambda w: 0.5 * (w[0] ** 2 + 100 * w[1] ** 2)
grad = lambda w: np.array([w[0], 100 * w[1]])
start = np.array([-10.0, 1.0])
lrs = np.round(np.concatenate([np.arange(0.001, 0.02, 0.001), np.arange(0.02, 1.01, 0.01)]), 4)


def run(opt, max_steps=5000, tol=1e-6):
    w, path = start.copy(), [start.copy()]
    for t in range(1, max_steps + 1):
        w = opt.step(w, grad(w))
        path.append(w.copy())
        if not np.isfinite(f(w)) or f(w) > 1e6:
            return None, np.array(path)
        if f(w) < tol:
            return t, np.array(path)
    return None, np.array(path)


# Plain SGD: the steep direction sets the speed limit
diverge = next(lr for lr in lrs if run(SGD(lr))[0] is None and f(run(SGD(lr))[1][-1]) > 1)
print(f"SGD stops converging at lr = {diverge} (theory: 2/100 = 0.02, set by the steep direction)")

makers = {"SGD": SGD, "Momentum (0.9)": Momentum, "RMSProp": RMSProp, "Adam": Adam}
best = {}
print(f"\n{'Optimizer':<16}{'best lr':>9}{'steps to loss < 1e-6':>23}")
for name, make in makers.items():
    results = [(run(make(lr))[0], lr) for lr in lrs]
    ok = [(s, lr) for s, lr in results if s is not None]
    steps, lr = min(ok)
    best[name] = (lr, steps)
    print(f"{name:<16}{lr:>9}{steps:>23}")

# Same valley rotated 45 degrees: the steep and shallow directions no longer line up with
# the parameters, so per-parameter step sizes (RMSProp, Adam) lose their easy advantage.
c = np.cos(np.pi / 4)
R = np.array([[c, -c], [c, c]])
H = R @ np.diag([1.0, 100.0]) @ R.T
f_rot = lambda w: 0.5 * w @ H @ w
grad_rot = lambda w: H @ w
f_axis, grad_axis = f, grad
f, grad = f_rot, grad_rot
print(f"\nSame valley rotated 45 degrees")
print(f"{'Optimizer':<16}{'best lr':>9}{'steps to loss < 1e-6':>23}")
for name, make in makers.items():
    ok = [(s_, lr) for s_, lr in ((run(make(lr))[0], lr) for lr in lrs) if s_ is not None]
    steps, lr = min(ok)
    print(f"{name:<16}{lr:>9}{steps:>23}")
f, grad = f_axis, grad_axis

print("\nSGD at its best lr, distance from the minimum along each axis after 100 steps:")
_, path = run(SGD(best["SGD"][0]), max_steps=100)
print(f"  x (shallow): {abs(path[100][0]):.3f}   y (steep): {abs(path[100][1]):.1e}")

xx, yy = np.meshgrid(np.linspace(-11, 2, 300), np.linspace(-1.4, 1.4, 300))
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.contour(xx, yy, 0.5 * (xx**2 + 100 * yy**2), levels=np.geomspace(0.05, 120, 14), colors="#bbb", linewidths=0.8)
colors = {"SGD": "#333333", "Momentum (0.9)": "#e2580a", "RMSProp": "#3b7dd8", "Adam": "#2a9d5c"}
for name, make in makers.items():
    lr, steps = best[name]
    _, path = run(make(lr), max_steps=60)
    ax.plot(path[:, 0], path[:, 1], "-o", ms=2, lw=1.2, color=colors[name], label=f"{name}, lr {lr}" + (" (jumps out of frame)" if name == "RMSProp" else ""))
ax.plot(0, 0, "k*", ms=12)
ax.set_xlim(-11, 2); ax.set_ylim(-1.6, 1.6)  # RMSProp's second step leaves the frame (y = -6.4)
ax.set_title("First 60 steps on f = 0.5(x² + 100y²), each at its best learning rate")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig("ravine_paths.png", dpi=120)
print("Saved ravine_paths.png")
