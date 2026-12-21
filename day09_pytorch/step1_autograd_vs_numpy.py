"""Day 9, step 1: PyTorch autograd vs my hand-written backprop from Day 8.

Build the same 3-5-4-1 network twice, with identical weights: once with the Day 8
NumPy MLP class, once in PyTorch. Compute the gradients of the same loss on the same
data. autograd should match the hand-written backward pass to floating-point precision.

Also the basics: a tensor with requires_grad=True records the operations done to it,
and loss.backward() fills .grad for every such tensor.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "day08_neural_nets"))
from mlp import MLP  # noqa: E402

torch.set_default_dtype(torch.float64)  # match NumPy's precision for the comparison

# Autograd on one number: y = x^3 + 2x, dy/dx = 3x^2 + 2 = 14 at x = 2
x = torch.tensor(2.0, requires_grad=True)
y = x**3 + 2 * x
y.backward()
print(f"d/dx (x^3 + 2x) at x=2: autograd {x.grad.item():.1f}, by hand {3 * 2**2 + 2}")

rng = np.random.default_rng(0)
X = rng.normal(size=(20, 3))
yv = rng.integers(0, 2, size=20).astype(float)

for act, torch_act in (("tanh", torch.tanh), ("relu", torch.relu), ("sigmoid", torch.sigmoid)):
    net = MLP([3, 5, 4, 1], activation=act, seed=1)
    gW, gb = net.backward(X, yv)

    Ws = [torch.tensor(W, requires_grad=True) for W in net.W]
    bs = [torch.tensor(b, requires_grad=True) for b in net.b]
    a = torch.tensor(X)
    for i, (W, b) in enumerate(zip(Ws, bs)):
        z = a @ W + b
        a = z if i == len(Ws) - 1 else torch_act(z)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(a.squeeze(1), torch.tensor(yv))
    loss.backward()

    diff = max(np.abs(t.grad.numpy() - g).max() for t, g in zip(Ws + bs, gW + gb))
    print(f"{act:<8} loss NumPy {net.loss(X, yv):.6f}, PyTorch {loss.item():.6f}; "
          f"largest gradient difference {diff:.1e}")
