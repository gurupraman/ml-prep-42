# Day 9 explained: PyTorch, autograd and the training loop

Day 8 built a network by hand in NumPy. Today rebuilds it in PyTorch, checks that autograd gives the same gradients, and measures what common training-loop mistakes cost. Reading that goes with it: the official PyTorch "Learn the Basics" tutorial and Hands-On ML chapter 10 (the ideas carry over from Keras).

## The ideas

**Tensors** are PyTorch's arrays: like NumPy arrays, but they can live on a GPU and can record the operations done to them.

**Autograd.** A tensor created with `requires_grad=True` (every `nn.Parameter` is one) records each operation into a graph. `loss.backward()` walks that graph backwards with the chain rule, which is exactly what Day 8's `backward()` did by hand, and adds the result into each parameter's `.grad`.

Note "adds". Gradients accumulate across `backward()` calls, which is useful for things like gradient accumulation over several small batches, and is also why every training step starts with `optimizer.zero_grad()`.

**`nn.Module`** holds layers and parameters. You write `forward()`; `backward()` comes free.

**The training loop.** Every PyTorch training step has the same five lines:

```python
optimizer.zero_grad()        # clear the gradients from the last step
logits = model(xb)           # forward pass
loss = loss_fn(logits, yb)   # compare with the labels
loss.backward()              # autograd fills .grad for every parameter
optimizer.step()             # update the weights
```

**Losses that take raw scores.** `BCEWithLogitsLoss` (binary) and `CrossEntropyLoss` (multi-class) apply the sigmoid or softmax themselves, in a numerically stable way. The model should output raw scores (logits), with no sigmoid or softmax at the end.

**`model.train()` and `model.eval()`** switch layers that behave differently while training. Dropout zeroes random neurons in train mode and does nothing in eval mode; batch normalisation uses batch statistics in train mode and stored averages in eval mode. Use `torch.no_grad()` during evaluation too, so no graph is recorded.

**Adam** keeps a running average of each parameter's gradient and of its square, and scales each parameter's step by them. In practice it needs much less learning-rate tuning than plain SGD.

**Early stopping:** track validation loss every epoch, save the weights (`model.state_dict()`) whenever it improves, stop after some number of epochs with no improvement (the patience), and reload the best weights.

## Step 1: `step1_autograd_vs_numpy.py`

The same 3-5-4-1 network with identical weights, once in Day 8's NumPy class and once in PyTorch, on the same 20 random rows.

| Activation | Loss (NumPy) | Loss (PyTorch) | Largest gradient difference |
| --- | --- | --- | --- |
| tanh | 0.662784 | 0.662784 | 6.9e-17 |
| ReLU | 0.727762 | 0.727762 | 2.8e-17 |
| sigmoid | 0.727651 | 0.727651 | 5.6e-17 |

Differences around 1e-17 are floating-point rounding, so autograd and the hand-written backprop compute the same thing. (This step uses float64 to make the comparison exact; PyTorch's default is float32.)

## Step 2: `step2_train_loop.py`

The Day 8 moons network (2-16-16-1, 337 parameters, same split) written as an `nn.Module` and trained with a `DataLoader`.

| Optimizer | Train loss, epoch 10 | Epoch 50 | Epoch 300 | Val | Test |
| --- | --- | --- | --- | --- | --- |
| SGD, lr 0.1 | 0.292 | 0.167 | 0.138 | 0.920 | 0.940 |
| Adam, lr 0.01 | 0.163 | 0.138 | 0.129 | 0.930 | 0.940 |

Day 8's NumPy version scored 0.935 on the same test set. The final accuracy is the same within noise; the speed is not. Epochs until training loss first fell below 0.2, over 5 seeds: SGD 33, 34, 60, 32 and 45; Adam 7, 7, 10, 6 and 8.

## Step 3: `step3_training_loop_bugs.py`

Four mistakes that raise no error. Each trained with Adam for 100 epochs from 5 seeds:

| Version | Mean test accuracy | Range |
| --- | --- | --- |
| Correct loop | 0.936 | 0.935–0.940 |
| No `optimizer.zero_grad()` | 0.631 | 0.500–0.765 |
| Sigmoid in the model and `BCEWithLogitsLoss` | 0.922 | 0.910–0.930 |

**No `zero_grad()`.** Each step's gradient is added to all the previous ones, so the update is driven by a running sum of old gradients rather than the current batch. Calling `backward()` 10 times on the same batch took the gradient norm from 0.154 to 1.538. One of the five runs ended at 0.500, which is guessing. The loss still prints every epoch, so nothing looks broken.

**Sigmoid twice.** The model's output is squashed to 0–1 and then squashed again inside the loss, so the loss can never push predictions all the way to 0 or 1, and gradients are flattened. It cost 1.4 points here. It's subtle because the model still mostly works. (On this version I used a 0.5 threshold, since its outputs are already probabilities.)

**No `model.eval()` with dropout.** The same model (dropout 0.3, trained correctly), scored on the test set 20 times. With `model.eval()`: 0.925 every time. Without it, dropout stays on and each call drops different neurons, so accuracy ranged from 0.885 to 0.935, and two calls on the same 200 test points disagreed on 18 of them. In production that means the same request can get different answers.

## Step 4: `step4_digits_early_stopping.py`

Ten-class digits, a 64-128-64-10 network with dropout 0.2 (17,226 parameters), `CrossEntropyLoss`, Adam, early stopping with patience 20.

- Best validation loss 0.0940 at epoch 24. Training continued to epoch 44, when patience ran out.
- By then training loss was 0.0007 and validation loss had risen to 0.1315: the network was memorising the training set.
- Test accuracy: 0.969 with the epoch-24 checkpoint and also 0.969 with the epoch-44 weights. Logistic regression on the same split: 0.964.

So the checkpoint didn't change test accuracy here. Validation loss got worse while accuracy stayed the same, which means the late model was more confident on the examples it got wrong rather than getting more of them wrong. On a larger, noisier problem that gap usually turns into lost accuracy. It's also cheap insurance: you train only as long as needed and you always keep the best weights. `early_stopping.png` plots both loss curves.

The network beat logistic regression by half a point on 360 test images, two images. Digits is a small, easy dataset where linear models already do well.

## Interview questions this covers

1. **What does `loss.backward()` do?** Walks the recorded graph backwards with the chain rule and adds each gradient into the parameter's `.grad`.
2. **Why call `optimizer.zero_grad()`?** Gradients accumulate by default. Without clearing, each update uses the sum of all past gradients. (Deliberate accumulation over several batches is the exception.)
3. **Why output logits and use `BCEWithLogitsLoss` or `CrossEntropyLoss`?** They combine the sigmoid or softmax with the log in a numerically stable way. Adding your own sigmoid applies it twice.
4. **What do `model.train()` and `model.eval()` change?** Dropout and batch normalisation behaviour. Forgetting `eval()` makes predictions random with dropout and wrong with batch norm.
5. **What does `torch.no_grad()` do?** Stops autograd recording, which saves memory and time during evaluation and inference.
6. **SGD vs Adam?** Adam adapts each parameter's step size and usually converges faster with less tuning; well-tuned SGD with momentum sometimes generalises slightly better on large vision models.
7. **How does early stopping work, and what does it save?** Monitor validation loss, checkpoint the best weights, stop after `patience` epochs without improvement. It's a form of regularisation and saves training time.
