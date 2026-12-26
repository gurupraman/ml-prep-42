"""Day 11, step 4: a task that needs attention, and what the trained model looks at.

Associative recall: a sequence of 6 (key, value) pairs followed by a query key, e.g.
    c 3  a 7  f 1  b 0  e 9  d 4  | f   ->  answer 1
Keys are 16 letters (distinct within a sequence), values are digits 0-9. The model
must find the query among the keys and return the value right after it.

Model: token + position embeddings, then 1 or 2 attention layers (each: 4-head
causal self-attention plus a small MLP, with residual connections), and a linear
readout from the last position. 3 seeds per depth.

Then, for a trained 2-layer model: in the last layer, where does the query position
put its attention? If it learned the task the way we'd expect, the biggest weight
should be on the matching value.
"""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)
N_PAIRS, N_KEYS, N_VALS = 6, 16, 10
L = 2 * N_PAIRS + 1
VOCAB = N_KEYS + N_VALS  # tokens 0..15 are keys, 16..25 are values


def make_batch(n, g):
    keys = torch.stack([torch.randperm(N_KEYS, generator=g)[:N_PAIRS] for _ in range(n)])
    vals = torch.randint(0, N_VALS, (n, N_PAIRS), generator=g)
    which = torch.randint(0, N_PAIRS, (n,), generator=g)
    seq = torch.empty(n, L, dtype=torch.long)
    seq[:, 0:-1:2], seq[:, 1:-1:2] = keys, vals + N_KEYS
    seq[:, -1] = keys[torch.arange(n), which]
    return seq, vals[torch.arange(n), which], 2 * which + 1  # answer and its value position


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mask = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)  # True = blocked

    def forward(self, h):
        x = self.n1(h)
        a, w = self.attn(x, x, x, attn_mask=self.mask, need_weights=True, average_attn_weights=True)
        h = h + a
        return h + self.mlp(self.n2(h)), w


class Model(nn.Module):
    def __init__(self, n_layers, d=64):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(L, d)
        self.blocks = nn.ModuleList(Block(d) for _ in range(n_layers))
        self.out = nn.Linear(d, N_VALS)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(L))
        weights = []
        for b in self.blocks:
            h, w = b(h)
            weights.append(w)
        return self.out(h[:, -1]), weights


g_test = torch.Generator().manual_seed(999)
Xte, yte, pos_te = make_batch(2000, g_test)
print(f"Chance level: {1 / N_VALS:.2f} (10 possible values)\n")
models = {}
for n_layers in (1, 2):
    accs = []
    for seed in range(3):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        m = Model(n_layers)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        for step in range(3000):
            x, y, _ = make_batch(128, g)
            loss = nn.functional.cross_entropy(m(x)[0], y)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            accs.append((m(Xte)[0].argmax(1) == yte).float().mean().item())
        models[(n_layers, seed)] = (m, accs[-1])
    print(f"{n_layers} attention layer{'s' if n_layers > 1 else ' '}: test accuracy {np.mean(accs):.3f}  "
          f"(seeds: {', '.join(f'{a:.3f}' for a in accs)})")

# Inspect the best 2-layer model's last-layer attention from the query position
m, acc = max((v for k, v in models.items() if k[0] == 2), key=lambda t: t[1])
with torch.no_grad():
    _, weights = m(Xte)
w_last = weights[-1][:, -1, :]  # (n, L): where the query position attends in the last layer
top = w_last.argmax(1)
on_value = (top == pos_te).float().mean().item()
on_key = (top == pos_te - 1).float().mean().item()
print(f"\nBest 2-layer model (test accuracy {acc:.3f}), last layer, attention from the query position:")
print(f"  biggest weight on the matching value:  {on_value:.1%} of test sequences")
print(f"  biggest weight on the matching key:    {on_key:.1%}")
print(f"  average weight on the matching value:  {w_last[torch.arange(len(pos_te)), pos_te].mean():.2f} "
      f"(uniform would be {1 / L:.2f})")

ex = 0
tokens = ["abcdefghijklmnop"[t] if t < N_KEYS else str(t - N_KEYS) for t in Xte[ex].tolist()]
print(f"\nExample: {' '.join(tokens[:-1])} | {tokens[-1]}  -> predicted "
      f"{m(Xte[ex:ex + 1])[0].argmax().item()}, answer {yte[ex].item()}")
print("  last-layer attention from the query: " +
      "  ".join(f"{t}:{w:.2f}" for t, w in zip(tokens, w_last[ex].tolist())))
