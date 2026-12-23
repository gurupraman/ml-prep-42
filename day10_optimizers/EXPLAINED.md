# Day 10 explained: optimizers and learning rate schedules

Today's build writes SGD, momentum, RMSProp and Adam from scratch, checks them against `torch.optim`, and tests them on a problem where the differences are easy to see. Reading that goes with it: Hands-On ML chapter 11, the "Faster Optimizers" and "Learning Rate Scheduling" sections, and Sebastian Ruder's blog post "An overview of gradient descent optimization algorithms".

## The ideas

All four optimizers take the gradient `g` and decide how far to move each weight.

| Optimizer | Update | What it adds |
| --- | --- | --- |
| SGD | `w -= lr * g` | nothing: step against the gradient |
| Momentum | `v = β·v + g`; `w -= lr * v` | a running sum of past gradients, so steps that agree build up speed and steps that flip sign cancel |
| RMSProp | `s = ρ·s + (1−ρ)·g²`; `w -= lr * g / (√s + ε)` | a separate step size per weight: weights with large gradients get smaller steps |
| Adam | momentum on `g` plus RMSProp on `g²`, both bias-corrected | both of the above; the usual default |

**Ill-conditioning.** When the loss is much steeper in some directions than others (a long, narrow valley), plain gradient descent has a problem. The steepest direction sets the largest learning rate that doesn't blow up, roughly `2 / curvature`, and at that rate the flat direction crawls. Momentum fixes it by building up speed along the flat direction. RMSProp and Adam fix it by giving each weight its own step size, which only works well when the steep and flat directions line up with individual weights.

**Bias correction in Adam.** `m` and `v` start at zero, so in the first steps they are underestimates. Adam divides them by `1 − β₁ᵗ` and `1 − β₂ᵗ` to undo that. Step 3 looks at what happens without it.

**Learning rate schedules** change the learning rate during training. Common ones: step decay (drop by 10× at set epochs), cosine (smooth decay to zero), and warmup (start small, ramp up, then decay; used in almost every transformer). The usual reasoning: a large rate early to make progress, a small rate late to settle into a minimum.

## The code: `optimizers.py`

Each optimizer is a small class with its state (`v`, `s`, `m`, `t`) and a `step(w, g)` method that returns the new weights. About 60 lines in total.

## Step 1: `step1_ravine.py`

Loss `f(x, y) = 0.5·(x² + 100·y²)`: the minimum is at (0, 0), and the valley is 100 times steeper in `y` than in `x`. Start at (−10, 1). For each optimizer I tried a grid of learning rates from 0.001 to 1.0 and kept the one that got the loss below 1e-6 in the fewest steps.

Plain SGD stops converging at lr 0.02, exactly `2 / 100` as the theory predicts. At its best rate (0.019), after 100 steps it had settled `y` to within 3e-5 but was still 1.47 from the minimum in `x`.

| Optimizer | Axis-aligned valley: best lr, steps | Same valley rotated 45°: best lr, steps |
| --- | --- | --- |
| SGD | 0.019, 463 | 0.019, 439 |
| Momentum (0.9) | 0.013, 139 | 0.004, 145 |
| RMSProp | 0.74, 7 | 0.14, 760 |
| Adam | 0.89, 104 | 1.0, 467 |

On the axis-aligned valley RMSProp looks unbeatable: 7 steps. But that valley is a best case for it. Its steep direction is exactly the `y` weight, so giving each weight its own step size solves the problem directly. When I rotated the same valley by 45°, so that each direction mixes both weights, RMSProp needed 760 steps, worse than plain SGD, and Adam slowed from 104 to 467. Momentum barely changed (139 vs 145), because it doesn't depend on how the valley lines up with the weights. Adam's best rate on the rotated valley was 1.0, the top of my grid, so it might do somewhat better with a larger rate.

Real networks have both kinds of structure, which is part of why Adam is a good default and also why well-tuned SGD with momentum is still competitive. Toy problems can make adaptive methods look better than they are. `ravine_paths.png` shows the first 60 steps of each optimizer on the axis-aligned valley.

## Step 2: `step2_match_torch.py`

Each of my optimizers and the matching `torch.optim` one, run for 200 steps from the same start with the same settings. The largest difference between the two paths was 8.9e-16 (SGD), 4.4e-16 (momentum), 0 (RMSProp) and 4.4e-16 (Adam): identical up to rounding. One detail I had to get right: PyTorch's momentum is `v = β·v + g`, without the `(1 − β)` factor some textbooks use, so the effective step is about 10 times larger for the same lr.

## Step 3: `step3_adam_bias_correction.py`

Bias correction is often explained as "without it, Adam's first steps would be too small". With the default betas (0.9 and 0.999) it's the opposite. Without correction, `m` is shrunk by `1 − 0.9ᵗ` but `√v` is shrunk by `√(1 − 0.999ᵗ)`, which is much smaller, so their ratio, and the step, comes out larger.

Size of the uncorrected step relative to the corrected one, with a constant gradient:

| Step | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 500 | 1,000 | 5,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ratio | 3.16× | 4.25× | 5.80× | 6.53× | 6.24× | 4.50× | 3.24× | 1.59× | 1.26× | 1.00× |

It peaks at 6.57× around step 12 and takes thousands of steps to settle. So the correction mainly protects the first few hundred steps from being too aggressive.

On the digits network (20 epochs, 5 seeds), using a custom optimizer with a switch:

| lr | Bias correction | Mean val accuracy | Worst seed | Highest batch loss, epoch 1 |
| --- | --- | --- | --- | --- |
| 0.001 | on | 0.975 | 0.972 | 2.31 |
| 0.001 | off | 0.973 | 0.969 | 2.31 |
| 0.01 | on | 0.963 | 0.953 | 2.31 |
| 0.01 | off | 0.951 | 0.944 | 3.95 |

At the default lr it barely matters. At a 10× larger lr, turning it off lets early steps get big enough to push the loss up (3.95 against a starting loss of about 2.3) and costs 1.2 points of accuracy. Warmup schedules address the same early-training problem from the outside.

## Step 4: `step4_lr_schedules.py`

SGD with momentum, peak lr 0.05, 30 epochs, 5 seeds:

| Schedule | Final val accuracy | Worst seed |
| --- | --- | --- |
| constant | 0.974 | 0.969 |
| step decay | 0.975 | 0.972 |
| cosine | 0.975 | 0.972 |
| warmup + cosine (OneCycleLR) | 0.976 | 0.969 |

No real difference: all four are within 0.2 points, less than the spread between seeds. Validation accuracy didn't move at all in the last 5 epochs for any schedule. The network fits the 1,078 training images perfectly within a few epochs, after which the gradients are close to zero and the learning rate has almost nothing to act on. Schedules matter on larger, noisier problems where training never fully fits the data, such as ImageNet or language models; digits is too easy to show it. `lr_schedules.png` plots the four schedules and the accuracy curves.

## Interview questions this covers

1. **Why does plain SGD struggle on ill-conditioned problems?** The steepest direction caps the learning rate at about `2 / largest curvature`, so the flattest direction moves very slowly.
2. **How does momentum help?** It accumulates gradients: consistent directions speed up, oscillating ones cancel out.
3. **How do RMSProp and Adam differ from momentum?** They scale each parameter's step by the inverse of its recent gradient size. That helps when the problem's difficult directions line up with individual parameters, and much less when they don't.
4. **What does bias correction do in Adam?** Removes the bias from initialising `m` and `v` at zero. With default betas, the uncorrected step is up to about 6.6× too large early in training, not too small.
5. **Why use warmup?** Early gradients and Adam's statistics are unreliable, so large early steps can destabilise training, especially in transformers. Starting with a small learning rate avoids that.
6. **Adam or SGD?** Adam converges faster with less tuning and is the default for transformers. SGD with momentum and a good schedule is still common for vision models and sometimes generalises slightly better.
