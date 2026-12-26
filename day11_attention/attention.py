"""Scaled dot-product attention and multi-head attention in NumPy.

attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
  Q: (n_queries, d_k)   what each position is looking for
  K: (n_keys, d_k)      what each position offers to be matched on
  V: (n_keys, d_v)      what each position passes on when matched
"""
import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)  # subtract the max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, mask=None, scale=True):
    """Returns (output, weights). mask: boolean array, True where attention is allowed."""
    scores = Q @ np.swapaxes(K, -1, -2)
    if scale:
        scores = scores / np.sqrt(Q.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    w = softmax(scores, axis=-1)
    return w @ V, w


def causal_mask(n):
    """Position i may attend to positions 0..i only (no peeking at the future)."""
    return np.tril(np.ones((n, n), dtype=bool))


def multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads, mask=None):
    """X: (n, d_model). Each W is (d_model, d_model). Splits d_model into n_heads heads."""
    n, d_model = X.shape
    d_head = d_model // n_heads
    split = lambda M: M.reshape(n, n_heads, d_head).transpose(1, 0, 2)  # (heads, n, d_head)
    Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)
    out, w = attention(Q, K, V, mask=mask)                               # each head separately
    out = out.transpose(1, 0, 2).reshape(n, d_model)                     # concatenate heads
    return out @ Wo, w
