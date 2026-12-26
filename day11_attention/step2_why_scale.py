"""Day 11, step 2: why attention divides by sqrt(d_k).

If the entries of q and k are independent with mean 0 and variance 1, their dot
product has variance d_k, so scores grow like sqrt(d_k). Large scores push softmax
towards a one-hot vector, and a saturated softmax passes back almost no gradient.

For d_k from 4 to 1024: 2,000 random queries, each against 16 random keys. Measured
with and without the 1/sqrt(d_k) scaling:
  - standard deviation of the scores
  - average largest attention weight (1/16 = 0.0625 is uniform, 1.0 is one-hot)
  - average size of the gradient of the output with respect to the scores
"""
import numpy as np

from attention import softmax

rng = np.random.default_rng(0)
n_q, n_k = 2000, 16
print(f"{'d_k':>5} | {'score std':>9} {'max weight':>11} {'grad size':>10} | "
      f"{'score std':>9} {'max weight':>11} {'grad size':>10}")
print(f"{'':>5} | {'--- without scaling ---':^32} | {'--- with 1/sqrt(d_k) ---':^32}")
rows = []
for d in (4, 16, 64, 256, 1024):
    q = rng.normal(size=(n_q, 1, d))
    k = rng.normal(size=(n_q, n_k, d))
    v = rng.normal(size=(n_q, n_k, 1))
    raw = (q @ np.swapaxes(k, -1, -2))[:, 0, :]          # (n_q, n_k)
    line = [d]
    for scores in (raw, raw / np.sqrt(d)):
        w = softmax(scores)
        # d(output)/d(scores) for output = w @ v: the softmax Jacobian times v
        J = w[:, :, None] * (np.eye(n_k)[None] - w[:, None, :])  # (n_q, n_k, n_k)
        g = np.linalg.norm((J @ v)[:, :, 0], axis=1)
        line += [scores.std(), w.max(axis=1).mean(), g.mean()]
    rows.append(line)
    print(f"{d:>5} | {line[1]:>9.1f} {line[2]:>11.3f} {line[3]:>10.4f} | {line[4]:>9.2f} {line[5]:>11.3f} {line[6]:>10.4f}")

d, *_ = rows[-1]
print(f"\nAt d_k = 1024 without scaling, the average largest weight is {rows[-1][2]:.3f}: "
      f"softmax has turned into argmax.")
print(f"Gradient size: {rows[-1][3]:.4f} unscaled vs {rows[-1][6]:.4f} scaled "
      f"({rows[-1][6] / rows[-1][3]:.0f}x larger with scaling)")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ds = [r[0] for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(ds, [r[2] for r in rows], "o-", color="#333333", label="no scaling")
axes[0].plot(ds, [r[5] for r in rows], "o-", color="#e2580a", label="divide by sqrt(d_k)")
axes[0].axhline(1 / n_k, ls="--", color="grey", lw=1)
axes[0].set_title("Average largest attention weight (16 keys)")
axes[1].plot(ds, [r[3] for r in rows], "o-", color="#333333", label="no scaling")
axes[1].plot(ds, [r[6] for r in rows], "o-", color="#e2580a", label="divide by sqrt(d_k)")
axes[1].set_title("Gradient size through softmax")
for ax in axes:
    ax.set_xscale("log", base=2); ax.set_xlabel("d_k"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("why_scale.png", dpi=120)
print("Saved why_scale.png")
