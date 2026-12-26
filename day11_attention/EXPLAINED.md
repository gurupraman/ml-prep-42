# Day 11 explained: attention from scratch

Today's build writes scaled dot-product attention and multi-head attention in NumPy, checks both against PyTorch, and runs three experiments on why attention is built the way it is. Reading that goes with it: Jay Alammar's "The Illustrated Transformer", section 3.2 of "Attention Is All You Need" (Vaswani et al., 2017), and the first hour of Andrej Karpathy's "Let's build GPT" video.

## The ideas

**Attention** lets each position in a sequence build its output from the other positions, choosing how much to take from each one. Every position produces three vectors from its input:

- a **query** `q`: what it's looking for
- a **key** `k`: what it can be matched on
- a **value** `v`: what it passes on if matched

```
attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

`Q Kᵀ` scores every query against every key (a dot product: high when they point the same way). Softmax turns each row of scores into weights that sum to 1. The output for each position is the weighted average of the values.

**Self-attention** is when Q, K and V all come from the same sequence, each through its own learned weight matrix.

**Multi-head attention** splits the model dimension into several smaller heads, runs attention in each one separately, concatenates the results and mixes them with one more matrix. Different heads can learn to look for different things.

**The causal mask** blocks each position from attending to later positions, by setting those scores to −∞ before the softmax. Language models need this so that predicting the next word can't peek at it.

**Positional information.** Attention compares positions by content only. Order has to be added separately, usually by adding a position embedding to each token embedding.

## The code: `attention.py`

`attention()` is five lines: scores, optional scaling, optional mask, softmax, weighted sum. `multi_head_attention()` reshapes into heads, calls `attention()` once for all heads, and joins them back.

## Step 1: `step1_attention_from_scratch.py`

**A small example to check by hand.** Keys [1, 0], [0, 1] and [1, 1]; query [0, 3]. The query's dot product is 0 with the first key and 3 with the other two, so the weights come out as 0.057, 0.472 and 0.472, and the output is mostly an average of the second and third values.

**Against PyTorch.** On random inputs my attention matched `torch.nn.functional.scaled_dot_product_attention` to 2.2e-16, and 1.4e-16 with the causal mask. With the mask, the weight matrix is lower-triangular: row 1 attends only to itself, row 2 to positions 1 and 2, and so on. My two-head attention matched `nn.MultiheadAttention` with the same weights to 1.1e-16. One detail: PyTorch stores the Q, K and V weights stacked in one `(3d, d)` matrix and computes `X @ W.T`, so the weights need transposing to compare.

## Step 2: `step2_why_scale.py`

If the entries of `q` and `k` have mean 0 and variance 1, their dot product has variance `d_k`. So without scaling, scores grow like `√d_k`, and softmax gets pushed towards putting all the weight on one key.

2,000 random queries, each against 16 random keys:

| d_k | Score std, unscaled | Largest weight, unscaled | Gradient size, unscaled | Score std, scaled | Largest weight, scaled | Gradient size, scaled |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 2.0 | 0.434 | 0.296 | 1.00 | 0.238 | 0.285 |
| 16 | 4.0 | 0.689 | 0.239 | 1.00 | 0.246 | 0.287 |
| 64 | 8.0 | 0.836 | 0.153 | 1.00 | 0.244 | 0.284 |
| 256 | 15.9 | 0.921 | 0.081 | 0.99 | 0.242 | 0.287 |
| 1024 | 32.2 | 0.961 | 0.040 | 1.01 | 0.248 | 0.292 |

Uniform weight over 16 keys would be 0.0625. Without scaling, at `d_k = 1024` the largest weight averages 0.961: softmax is effectively picking one key, and the gradient flowing back through it is 7 times smaller than with scaling. With scaling, every measure stays the same at every size. That's the whole reason for the `√d_k`: the model's dimension can grow without the softmax saturating. `why_scale.png` plots both columns.

## Step 3: `step3_position_blind.py`

**Shuffle check.** One attention layer on a random sequence of 8 positions, then the same sequence shuffled. The outputs come out shuffled the same way (max difference 6e-8, float32 rounding), and after averaging over positions they are identical. Attention by itself has no idea which position is which.

**A task that depends on order.** Sequences of 8 digits; the label is 1 if the first digit is larger than the last. Model: embeddings, one attention layer, average over positions, linear output. Three seeds each:

| Model | Test accuracy |
| --- | --- |
| No position information | 0.504 (0.506, 0.503, 0.504) |
| With learned position embeddings | 1.000 (all three seeds) |

Without positions, the model can see which digits are present but not where they are, so it can't do better than guessing. Adding one learned vector per position fixed it completely.

## Step 4: `step4_key_value_recall.py`

Associative recall: 6 key–value pairs, then a query key, and the model must output the value that followed that key.

```
a 2  c 1  d 3  j 0  e 0  i 2 | i   ->  2
```

Models: token and position embeddings, 1 or 2 attention blocks (causal self-attention plus a small MLP, with residual connections and layer norm), and a readout from the last position. 3,000 training steps, three seeds each, tested on 2,000 new sequences (chance is 10%):

| Depth | Test accuracy |
| --- | --- |
| 1 attention layer | 0.328 (0.333, 0.326, 0.326) |
| 2 attention layers | 1.000 (all three seeds) |

The task needs two steps. The query matches a key, but the answer sits in the position after that key. One layer can find the matching key, but it can't also fetch the token next to it. With two layers, the first can copy each key into the value position after it, and the second can then match the query directly against those value positions. This two-step pattern is the "induction head" described in Anthropic's interpretability research, and it's one reason depth matters in transformers. I haven't checked what the first layer does in my model; that would be the next thing to look at.

What I did check: in the best 2-layer model, the last layer's attention from the query position. Its largest weight was on the matching value in 100% of test sequences, never on the matching key, and the average weight on the right value was 0.88, against 0.08 for uniform. In the example above, 0.98 of the query's attention went to the "2" after the "i".

This step takes about 5 minutes on 2 CPU cores.

## Interview questions this covers

1. **Explain attention in one sentence.** Each position scores every other position by comparing its query with their keys, turns the scores into weights with a softmax, and outputs the weighted average of their values.
2. **Why divide by √d_k?** Dot products of random vectors have variance `d_k`. Without scaling, larger models get saturated softmaxes and tiny gradients.
3. **Why multiple heads?** Each head can learn a different kind of relationship (position, syntax, a specific lookup) at the same cost as one big head.
4. **What does the causal mask do and when is it needed?** It sets scores for future positions to −∞, so autoregressive models can't see the token they're predicting.
5. **Why do transformers need positional encodings?** Self-attention is permutation-equivariant: without position information, shuffling the input just shuffles the output.
6. **What's the cost of attention?** O(n²) in sequence length for both compute and memory, from the n × n score matrix. That's the motivation for FlashAttention, sparse attention and other efficient variants.
7. **Why might a task need two attention layers?** When the answer depends on a position found through another position, like the token following a matching key. That needs one hop to move information and a second to look it up.
