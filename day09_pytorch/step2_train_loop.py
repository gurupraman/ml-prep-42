"""Day 9, step 2: the standard PyTorch training loop, on the Day 8 moons data.

The five lines every PyTorch training step has:
    optimizer.zero_grad()      # clear gradients from the previous step
    logits = model(xb)         # forward pass
    loss = loss_fn(logits, yb) # BCEWithLogitsLoss applies the sigmoid itself
    loss.backward()            # autograd computes every gradient
    optimizer.step()           # update the weights
Then compare plain SGD (Day 8's update rule) with Adam.
"""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import Net, accuracy, moons_tensors

(X_tr, y_tr), (X_val, y_val), (X_te, y_te) = moons_tensors()


def train(opt_name, lr, epochs=300, seed=0):
    torch.manual_seed(seed)
    model = Net()
    opt = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[opt_name](model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    curve = []
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            curve.append(loss_fn(model(X_tr), y_tr).item())
    return model, curve


n_params = sum(p.numel() for p in Net().parameters())
print(f"Network 2-16-16-1: {n_params} parameters (Day 8's NumPy version had 337)\n")
print(f"{'Optimizer':<16}{'loss ep 10':>11}{'ep 50':>8}{'ep 300':>8}{'val':>8}{'test':>8}")
for name, lr in (("sgd", 0.1), ("adam", 0.01)):
    model, curve = train(name, lr)
    print(f"{name.upper() + f', lr {lr}':<16}{curve[9]:>11.3f}{curve[49]:>8.3f}{curve[-1]:>8.3f}"
          f"{accuracy(model, X_val, y_val):>8.3f}{accuracy(model, X_te, y_te):>8.3f}")
print("\nDay 8, my NumPy network with SGD lr 0.1: test 0.935")

# Epochs to reach a training loss of 0.2, over 5 seeds
print("\nEpochs until training loss first drops below 0.2 (5 seeds)")
for name, lr in (("sgd", 0.1), ("adam", 0.01)):
    eps = [next(i + 1 for i, v in enumerate(train(name, lr, epochs=150, seed=s)[1]) if v < 0.2) for s in range(5)]
    print(f"  {name.upper():<5} {eps}")
