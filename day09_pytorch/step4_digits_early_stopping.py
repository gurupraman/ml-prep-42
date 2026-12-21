"""Day 9, step 4: a multi-class network on the digits data, with early stopping.

Digits: 1,797 images of 8x8 pixels, 10 classes. Split 60/20/20, scaled on train.
Network 64 -> 128 -> 64 -> 10 with ReLU and dropout 0.2; CrossEntropyLoss (it applies
softmax itself, so the model outputs raw scores). Adam lr 1e-3, up to 200 epochs.

Early stopping: keep the weights from the epoch with the lowest validation loss
(saved with state_dict), stop after 20 epochs without improvement, and score the test
set once with those weights. Compared with simply taking the last epoch.
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=0)
sc = StandardScaler().fit(X_tr)
f = lambda a: torch.tensor(sc.transform(a), dtype=torch.float32)
Xt, Xv, Xs = f(X_tr), f(X_val), f(X_te)
yt, yv, ys = (torch.tensor(a) for a in (y_tr, y_val, y_te))

model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2),
                      nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
loader = DataLoader(TensorDataset(Xt, yt), batch_size=32, shuffle=True)


def evaluate(X_, y_):
    model.eval()
    with torch.no_grad():
        logits = model(X_)
        return loss_fn(logits, y_).item(), (logits.argmax(1) == y_).float().mean().item()


best_loss, best_state, best_epoch, patience, hist = float("inf"), None, 0, 20, []
for epoch in range(1, 201):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt.step()
    tr_loss, _ = evaluate(Xt, yt)
    va_loss, va_acc = evaluate(Xv, yv)
    hist.append((tr_loss, va_loss))
    if va_loss < best_loss:
        best_loss, best_state, best_epoch = va_loss, copy.deepcopy(model.state_dict()), epoch
    elif epoch - best_epoch >= patience:
        break

last_epoch = epoch
_, last_test = evaluate(Xs, ys)
last_val_loss = hist[-1][1]
model.load_state_dict(best_state)
_, best_test = evaluate(Xs, ys)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Best validation loss {best_loss:.4f} at epoch {best_epoch}; stopped at epoch {last_epoch}")
print(f"Validation loss at the last epoch: {last_val_loss:.4f}; training loss {hist[-1][0]:.4f}")
print(f"Test accuracy, weights from the last epoch: {last_test:.3f}")
print(f"Test accuracy, best checkpoint (scored once): {best_test:.3f}")
lr = LogisticRegression(max_iter=5000).fit(sc.transform(X_tr), y_tr)
print(f"Logistic regression on the same split:       {lr.score(sc.transform(X_te), y_te):.3f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, len(hist) + 1), [h[0] for h in hist], label="train loss", color="#333333")
ax.plot(range(1, len(hist) + 1), [h[1] for h in hist], label="validation loss", color="#e2580a")
ax.axvline(best_epoch, ls="--", color="grey", lw=1)
ax.text(best_epoch + 1, max(h[1] for h in hist) * 0.8, f"best checkpoint\nepoch {best_epoch}", fontsize=9)
ax.set_yscale("log")
ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss (log scale)")
ax.set_title("Digits: early stopping on validation loss")
ax.legend(loc="lower left"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("early_stopping.png", dpi=120)
print("Saved early_stopping.png")
