"""Day 11, step 3: attention can't see word order unless you tell it.

Self-attention compares every position with every other position by content only.
Shuffle the input and each output row moves with its input row, but nothing else
changes. So a model built only from attention and pooling can't tell "dog bites man"
from "man bites dog".

  A. Shuffle check: one attention layer on a random sequence, before and after shuffling.
  B. Task: sequences of 8 digits (0-9). Label 1 if the first digit is larger than the
     last, else 0 (ties dropped). Same tokens, different order -> different label.
     Model: token embedding (+ optional learned position embedding), one 4-head
     self-attention layer, mean pooling, linear output. 3 seeds each.
"""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)

# A. Permutation check
torch.manual_seed(0)
attn = nn.MultiheadAttention(16, 4, batch_first=True)
x = torch.randn(1, 8, 16)
perm = torch.randperm(8)
out, _ = attn(x, x, x)
out_p, _ = attn(x[:, perm], x[:, perm], x[:, perm])
print("A. One attention layer, input shuffled")
print(f"   outputs shuffled the same way match: max difference {(out[:, perm] - out_p).abs().max():.1e}")
print(f"   mean-pooled outputs match:           max difference {(out.mean(1) - out_p.mean(1)).abs().max():.1e}")


def make_data(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 10, (n * 2, 8), generator=g)
    keep = x[:, 0] != x[:, -1]
    x = x[keep][:n]
    return x, (x[:, 0] > x[:, -1]).float()


class Model(nn.Module):
    def __init__(self, use_position, d=32):
        super().__init__()
        self.tok = nn.Embedding(10, d)
        self.pos = nn.Embedding(8, d) if use_position else None
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.shape[1]))
        a, _ = self.attn(h, h, h)
        return self.out((h + a).mean(1)).squeeze(1)


Xtr, ytr = make_data(8000, 0)
Xte, yte = make_data(2000, 1)
print(f"\nB. First digit > last digit? Train {len(Xtr)}, test {len(Xte)}, positive rate {ytr.mean():.2f}")
for use_pos in (False, True):
    accs = []
    for seed in range(3):
        torch.manual_seed(seed)
        m = Model(use_pos)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        for step in range(1500):
            idx = torch.randint(0, len(Xtr), (128,))
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            accs.append(((m(Xte) > 0).float() == yte).float().mean().item())
    label = "with position embeddings" if use_pos else "no position information"
    print(f"   {label:<26} test accuracy {np.mean(accs):.3f}  (seeds: {', '.join(f'{a:.3f}' for a in accs)})")
