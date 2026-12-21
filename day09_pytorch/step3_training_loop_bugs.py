"""Day 9, step 3: four common PyTorch training-loop bugs, and what each one costs.

None of these raise an error. The code runs, the loss prints, and the model is worse.
All runs: moons data, the 2-16-16-1 network, Adam lr 0.01, 100 epochs, 5 seeds each.
  1. correct loop
  2. forgot optimizer.zero_grad(): gradients add up across steps
  3. sigmoid applied twice: torch.sigmoid in the model AND BCEWithLogitsLoss
  4. dropout model evaluated without model.eval(): predictions change on every call
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import Net, moons_tensors

torch.set_num_threads(1)
(X_tr, y_tr), (X_val, y_val), (X_te, y_te) = moons_tensors()


def train(seed, zero_grad=True, double_sigmoid=False, dropout=0.0, epochs=100):
    torch.manual_seed(seed)
    model = Net(dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    out = (lambda x: torch.sigmoid(model(x))) if double_sigmoid else model
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            if zero_grad:
                opt.zero_grad()
            loss = loss_fn(out(xb), yb)
            loss.backward()
            opt.step()
    return model, out


def test_acc(out, model, eval_mode=True, threshold=0.0):
    model.eval() if eval_mode else model.train()
    with torch.no_grad():
        return ((out(X_te) > threshold).float() == y_te).float().mean().item()


def report(name, accs):
    accs = np.array(accs)
    print(f"{name:<44}{accs.mean():>7.3f}   (min {accs.min():.3f}, max {accs.max():.3f})")


print(f"{'Test accuracy over 5 seeds':<44}{'mean':>7}")
report("1. Correct loop", [test_acc(*train(s)[::-1]) for s in range(5)])
report("2. No optimizer.zero_grad()", [test_acc(*train(s, zero_grad=False)[::-1]) for s in range(5)])
# with a double sigmoid the output is a probability, so "> 0" is always true; use 0.5
report("3. Sigmoid twice", [test_acc(*train(s, double_sigmoid=True)[::-1], threshold=0.5) for s in range(5)])

print("\n4. Dropout 0.3, trained correctly; then evaluated 20 times")
model, out = train(0, dropout=0.3)
with_eval = [test_acc(out, model, eval_mode=True) for _ in range(20)]
without = [test_acc(out, model, eval_mode=False) for _ in range(20)]
print(f"   with model.eval():    {min(with_eval):.3f} to {max(with_eval):.3f} (same answer every time)")
print(f"   without model.eval(): {min(without):.3f} to {max(without):.3f}")
model.train()
with torch.no_grad():
    a, b = (model(X_te[:200]) > 0), (model(X_te[:200]) > 0)
print(f"   two calls on the same 200 test points disagree on {(a != b).sum().item()} of them")

# What zero_grad's absence does to the update: gradient size after k steps without clearing
torch.manual_seed(0)
model = Net()
loss_fn = nn.BCEWithLogitsLoss()
xb, yb = X_tr[:32], y_tr[:32]
norms = []
for k in range(1, 11):
    loss_fn(model(xb), yb).backward()
    norms.append(torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item())
print(f"\nWithout zero_grad, the same batch's gradient norm after 1, 5, 10 backward calls: "
      f"{norms[0]:.3f}, {norms[4]:.3f}, {norms[9]:.3f}")
