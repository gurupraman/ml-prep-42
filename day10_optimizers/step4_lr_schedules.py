"""Day 10, step 4: learning rate schedules on the digits network.

SGD with momentum 0.9, peak lr 0.05, 30 epochs, batch 32, 5 seeds per schedule:
  constant      lr stays at 0.05
  step decay    x0.1 at epochs 15 and 25
  cosine        smooth decay from 0.05 to 0 (CosineAnnealingLR)
  warmup+cosine OneCycleLR: rises to 0.05 over the first 30% of steps, then decays
Reported: validation accuracy at the end, and how much it moves over the last 5 epochs
(a model still bouncing around at the end is a sign the lr never came down).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
X_val, _, y_val, _ = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=0)
sc = StandardScaler().fit(X_tr)
Xt, Xv = (torch.tensor(sc.transform(a), dtype=torch.float32) for a in (X_tr, X_val))
yt, yv = torch.tensor(y_tr), torch.tensor(y_val)
EPOCHS, LR, BATCH = 30, 0.05, 32
steps_per_epoch = int(np.ceil(len(Xt) / BATCH))


def make_sched(name, opt):
    if name == "constant":
        return None, False
    if name == "step decay":
        return torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[15, 25], gamma=0.1), False
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS), False
    return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_per_epoch,
                                               pct_start=0.3), True  # stepped every batch


def train(name, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    sched, per_batch = make_sched(name, opt)
    loss_fn, g = nn.CrossEntropyLoss(), torch.Generator().manual_seed(seed)
    accs, lrs = [], []
    for _ in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(Xt), generator=g).split(BATCH):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
            lrs.append(opt.param_groups[0]["lr"])
            if sched and per_batch:
                sched.step()
        if sched and not per_batch:
            sched.step()
        model.eval()
        with torch.no_grad():
            accs.append((model(Xv).argmax(1) == yv).float().mean().item())
    return np.array(accs), lrs


names = ["constant", "step decay", "cosine", "warmup+cosine"]
print(f"{'Schedule':<15}{'final val acc':>14}{'min':>7}{'swing, last 5 epochs':>22}")
curves, lr_curves = {}, {}
for name in names:
    runs = [train(name, s) for s in range(5)]
    finals = [r[0][-1] for r in runs]
    swing = np.mean([r[0][-5:].max() - r[0][-5:].min() for r in runs])
    curves[name] = np.mean([r[0] for r in runs], axis=0)
    lr_curves[name] = runs[0][1]
    print(f"{name:<15}{np.mean(finals):>14.3f}{min(finals):>7.3f}{swing:>22.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
colors = dict(zip(names, ["#333333", "#3b7dd8", "#e2580a", "#2a9d5c"]))
for name in names:
    axes[0].plot(np.arange(len(lr_curves[name])) / steps_per_epoch, lr_curves[name], color=colors[name], label=name)
    axes[1].plot(range(1, EPOCHS + 1), curves[name], color=colors[name], label=name)
axes[0].set_title("Learning rate"); axes[0].set_xlabel("epoch")
axes[1].set_title("Validation accuracy (mean of 5 seeds)"); axes[1].set_xlabel("epoch"); axes[1].set_ylim(0.9, 0.99)
for ax in axes:
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("lr_schedules.png", dpi=120)
print("Saved lr_schedules.png")
