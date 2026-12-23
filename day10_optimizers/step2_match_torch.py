"""Day 10, step 2: my NumPy optimizers vs torch.optim, step for step.

Same loss as step 1 (the axis-aligned valley), same start, same settings, 200 steps.
If the update rules are the same, the two paths should be identical up to rounding.
"""
import numpy as np
import torch

from optimizers import SGD, Adam, Momentum, RMSProp

torch.set_default_dtype(torch.float64)
H = np.diag([1.0, 100.0])
start = np.array([-10.0, 1.0])

pairs = {
    "SGD": (SGD(0.019), lambda p: torch.optim.SGD(p, lr=0.019)),
    "Momentum": (Momentum(0.013, beta=0.9), lambda p: torch.optim.SGD(p, lr=0.013, momentum=0.9)),
    "RMSProp": (RMSProp(0.01, rho=0.99), lambda p: torch.optim.RMSprop(p, lr=0.01, alpha=0.99, eps=1e-8)),
    "Adam": (Adam(0.1), lambda p: torch.optim.Adam(p, lr=0.1, betas=(0.9, 0.999), eps=1e-8)),
}
for name, (mine, make_torch) in pairs.items():
    w = start.copy()
    wt = torch.tensor(start, requires_grad=True)
    opt = make_torch([wt])
    worst = 0.0
    for _ in range(200):
        w = mine.step(w, H @ w)
        opt.zero_grad()
        (0.5 * wt @ torch.tensor(H) @ wt).backward()
        opt.step()
        worst = max(worst, np.abs(w - wt.detach().numpy()).max())
    print(f"{name:<9} after 200 steps: mine {np.round(w, 6).tolist()}, torch {np.round(wt.detach().numpy(), 6).tolist()}, "
          f"largest difference {worst:.1e}")
