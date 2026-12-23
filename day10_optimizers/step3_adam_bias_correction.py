"""Day 10, step 3: what Adam's bias correction actually does.

m and v start at 0, so early on they are biased towards 0. Adam divides by (1 - b1^t)
and (1 - b2^t) to fix that. It's often explained as "without it, the first steps are
too small". With the default betas the opposite is true: m is shrunk by (1 - b1^t)
but sqrt(v) is shrunk much more, by sqrt(1 - b2^t), so the uncorrected step is LARGER.

  A. The size of the uncorrected step relative to the corrected one, for steps 1..5000,
     with a constant gradient.
  B. Train the Day 9 digits network with and without bias correction, 5 seeds,
     at lr 1e-3 and 1e-2.
"""
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

b1, b2 = 0.9, 0.999
t = np.arange(1, 5001)
ratio = np.sqrt(1 - b2**t) ** -1 * (1 - b1**t)  # uncorrected / corrected step, constant gradient
print("A. Uncorrected step size / corrected step size (constant gradient, default betas)")
for k in (1, 2, 5, 10, 20, 50, 100, 500, 1000, 5000):
    print(f"   step {k:>5}: {ratio[k - 1]:6.2f}x")
print(f"   peak {ratio.max():.2f}x at step {ratio.argmax() + 1}")

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=0)
sc = StandardScaler().fit(X_tr)
Xt, Xv = (torch.tensor(sc.transform(a), dtype=torch.float32) for a in (X_tr, X_val))
yt, yv = torch.tensor(y_tr), torch.tensor(y_val)


class MyAdam(torch.optim.Optimizer):
    """Adam with a switch for bias correction (same maths as optimizers.Adam)."""

    def __init__(self, params, lr, bias_correction=True, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, bc=bias_correction))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                st = self.state[p]
                if not st:
                    st["t"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                st["t"] += 1
                st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                m, v = st["m"], st["v"]
                if g["bc"]:
                    m, v = m / (1 - b1 ** st["t"]), v / (1 - b2 ** st["t"])
                p.sub_(g["lr"] * m / (v.sqrt() + g["eps"]))


def train(lr, bc, seed, epochs=20):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    opt, loss_fn = MyAdam(model.parameters(), lr=lr, bias_correction=bc), nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    first_epoch_peak = 0.0
    for epoch in range(epochs):
        for idx in torch.randperm(len(Xt), generator=g).split(32):
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            if epoch == 0:
                first_epoch_peak = max(first_epoch_peak, loss.item())
    with torch.no_grad():
        acc = (model(Xv).argmax(1) == yv).float().mean().item()
    return acc, first_epoch_peak


print("\nB. Digits network, 20 epochs, validation accuracy over 5 seeds")
print(f"{'lr':>6}  {'bias correction':<16}{'mean val acc':>13}{'min':>7}{'highest batch loss, epoch 1':>30}")
for lr in (1e-3, 1e-2):
    for bc in (True, False):
        res = [train(lr, bc, s) for s in range(5)]
        accs, peaks = [r[0] for r in res], [r[1] for r in res]
        print(f"{lr:>6}  {'on' if bc else 'off':<16}{np.mean(accs):>13.3f}{min(accs):>7.3f}{np.median(peaks):>30.2f}")
