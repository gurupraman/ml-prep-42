"""Day 11, step 1: attention from scratch, checked against PyTorch.

  A. A hand-made example: 3 positions and one query, small enough to check by hand.
  B. Random Q, K, V: my attention vs torch.nn.functional.scaled_dot_product_attention,
     with and without a causal mask.
  C. My multi-head attention vs torch.nn.MultiheadAttention with the same weights.
"""
import numpy as np
import torch

from attention import attention, causal_mask, multi_head_attention

np.set_printoptions(precision=3, suppress=True)
torch.set_default_dtype(torch.float64)

# A. Keys describe 3 positions; the query matches keys 2 and 3 equally well and key 1 poorly
K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
V = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
q = np.array([[0.0, 3.0]])
out, w = attention(q, K, V)
print("A. Query [0, 3] against keys [1,0] [0,1] [1,1]")
print(f"   weights {w[0]}  -> output {out[0]} (a weighted average of the values)")

# B. Random inputs vs PyTorch
rng = np.random.default_rng(0)
Q, K, V = rng.normal(size=(6, 8)), rng.normal(size=(6, 8)), rng.normal(size=(6, 8))
F = torch.nn.functional.scaled_dot_product_attention
t = lambda a: torch.tensor(a)[None]
mine, _ = attention(Q, K, V)
ref = F(t(Q), t(K), t(V))[0].numpy()
mine_c, w_c = attention(Q, K, V, mask=causal_mask(6))
ref_c = F(t(Q), t(K), t(V), is_causal=True)[0].numpy()
print(f"\nB. vs PyTorch: largest difference {np.abs(mine - ref).max():.1e}; "
      f"with causal mask {np.abs(mine_c - ref_c).max():.1e}")
print("   causal attention weights (row = query position, column = key position):")
print(np.round(w_c, 2))

# C. Multi-head attention vs nn.MultiheadAttention
d_model, n_heads, n = 8, 2, 5
X = rng.normal(size=(n, d_model))
mha = torch.nn.MultiheadAttention(d_model, n_heads, bias=False, batch_first=True)
Wqkv = mha.in_proj_weight.detach().numpy()          # PyTorch stores (3*d, d) and computes X @ W.T
Wq, Wk, Wv = (Wqkv[i * d_model:(i + 1) * d_model].T for i in range(3))
Wo = mha.out_proj.weight.detach().numpy().T
mine_mha, _ = multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads)
ref_mha = mha(t(X), t(X), t(X), need_weights=False)[0][0].detach().numpy()
print(f"\nC. Multi-head attention (2 heads) vs nn.MultiheadAttention: largest difference "
      f"{np.abs(mine_mha - ref_mha).max():.1e}")
