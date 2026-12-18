# Day 8 explained: neural networks and backpropagation from scratch

Today's network is written in plain NumPy, including backpropagation, and checked against numerical gradients and against scikit-learn. Reading that goes with it: Hands-On ML chapter 10 (up to Keras), and Andrej Karpathy's micrograd video.

## The ideas

**A neuron** computes a weighted sum of its inputs plus a bias, then applies a non-linear function: `a = f(x @ w + b)`. Logistic regression is one neuron with a sigmoid.

**A layer** is many neurons side by side, written as a matrix: `A = f(X @ W + b)`. A network stacks layers, so the output of one becomes the input of the next. Without the non-linear `f`, stacking does nothing: several linear layers multiply out to one linear layer.

**Activation functions:**

| Name | Formula | Derivative | Notes |
| --- | --- | --- | --- |
| sigmoid | `1 / (1 + e^-z)` | `a(1 − a)`, at most 0.25 | squashes to 0–1; gradients shrink in deep nets |
| tanh | `(e^z − e^-z) / (e^z + e^-z)` | `1 − a²`, at most 1 | centred on 0 |
| ReLU | `max(0, z)` | 1 if `z > 0`, else 0 | the default for hidden layers; neurons can "die" if `z` stays negative |

**The loss** here is binary cross-entropy (log loss), the same as Day 3. With a sigmoid output, its gradient at the output's pre-activation is simply `p − y`.

**Backpropagation** is the chain rule applied layer by layer, from the output back to the input. For each layer `i`, with `delta` the gradient of the loss with respect to that layer's pre-activation `z`:

```
dW[i] = a[i-1].T @ delta          # how the loss changes with this layer's weights
db[i] = delta.sum(axis=0)
delta = (delta @ W[i].T) * f'(z[i-1])   # pass the gradient to the layer below
```

The last line is where gradients can vanish: every layer multiplies by `f'`, and sigmoid's `f'` is never more than 0.25.

**Initialisation:** weights start random so that neurons differ. Scale matters: He initialisation (variance `2 / fan_in`) for ReLU, and variance `1 / fan_in` for tanh and sigmoid. Both keep the signal from growing or shrinking at every layer.

## The network: `mlp.py`

About 80 lines. `MLP([2, 16, 16, 1], activation="relu")` builds a network with 2 inputs, two hidden layers of 16 and one sigmoid output. `forward` keeps every layer's `z` and `a` in a cache; `backward` walks that cache in reverse to get the gradients; `fit` runs mini-batch gradient descent.

## Step 1: `step1_xor.py`

XOR has four points: (0,0) and (1,1) are class 0, (0,1) and (1,0) are class 1. No single straight line separates them.

- Logistic regression predicted 0 for every point: 50% accuracy.
- A network with one hidden layer and tanh, trained with my own gradient descent, from 50 different random starts:

| Hidden neurons | Solved XOR |
| --- | --- |
| 2 | 27 of 50 starts |
| 3 | 43 of 50 |
| 4 | 49 of 50 |
| 8 | 50 of 50 |

Two neurons are enough to represent XOR, but from about half the starting points gradient descent gets stuck in a poor solution. Extra neurons give it more ways to reach a good one, so wider networks are easier to train even when the smaller one could do the job. This is one reason real networks are much larger than the minimum needed.

In a 2-neuron run that worked, the hidden layer mapped both class 0 corners to about (0.97, −0.97) and the class 1 corners to (1.0, 0.97) and (−0.97, −1.0). In that new space a straight line separates them, which the output neuron then draws. This is the same idea as Day 6's hand-made radius feature for the circles, except the network learns the feature itself.

On noisy XOR (400 points around the corners), logistic regression scored 0.50 on the test set and scikit-learn's MLP with 4 hidden neurons scored 1.00.

## Step 2: `step2_gradient_check.py`

The standard way to test a backward pass. For every parameter, nudge it by `eps = 1e-5` up and down, recompute the loss, and use `(L(w + eps) − L(w − eps)) / (2·eps)` as the gradient. Compare with backprop using the relative error `|a − b| / (|a| + |b|)`.

| Network 3-5-4-1 (49 parameters) | Max relative error |
| --- | --- |
| tanh | 8.0e-09 |
| sigmoid | 5.0e-08 |
| ReLU | 7.7e-09 |
| tanh, with the activation derivative left out (a planted bug) | 5.4e-01 |

Below about 1e-7 means correct; the bug is about seven orders of magnitude worse and impossible to miss. Numerical gradients need two loss computations per parameter, so they're only for testing on small networks, never for training.

## Step 3: `step3_train_moons.py`

make_moons with 1,000 points and noise 0.25, split 60/20/20, scaled using the training rows only.

| Model | Train | Val | Test |
| --- | --- | --- | --- |
| Logistic regression | 0.847 | 0.835 | 0.885 |
| My NumPy MLP 2-16-16-1 (337 parameters) | 0.948 | 0.915 | 0.935 |
| scikit-learn MLPClassifier (16, 16), same settings | 0.945 | 0.920 | 0.935 |

My network and scikit-learn's agree on 99% of test points. Training loss went from 0.354 after the first epoch to 0.137 after 300. `moons_boundary.png` shows the straight boundary of logistic regression next to the curved one the network learned.

## Step 4: `step4_what_changes_training.py`

**A. Depth and activation.** A network with 8 hidden layers of 16 neurons, medians over 5 random starts:

| Activation | Gradient size, first layer | Last hidden layer | Ratio | Val accuracy after 100 epochs |
| --- | --- | --- | --- | --- |
| sigmoid | 3.4e-06 | 2.1e-02 | 1.2e-04 | 0.500 (every start) |
| tanh | 1.0e-01 | 2.0e-01 | 3.3e-01 | 0.924 |
| ReLU | 1.1e-01 | 2.5e-01 | 3.5e-01 | 0.920 |

With sigmoid, the gradient reaching the first layer is about 8,000 times smaller than at the last hidden layer, because each layer multiplies it by at most 0.25. The early layers barely move, and the network never got past guessing. That's the vanishing gradient problem, and the main reason ReLU replaced sigmoid in hidden layers. (Batch normalisation and residual connections, later in the plan, are other fixes.)

**B. Learning rate** for the 2-16-16-1 ReLU network, 300 epochs:

| Learning rate | Final train loss | Val accuracy |
| --- | --- | --- |
| 0.001 | 0.284 | 0.870 |
| 0.01 | 0.149 | 0.925 |
| 0.1 | 0.137 | 0.915 |
| 1.0 | 0.134 | 0.915 |
| 5.0 | 0.910 | 0.500 |

Too small and it's still learning after 300 epochs; too large and it diverges, the same pattern as Day 2's linear regression. Between 0.01 and 1.0 the results are within noise on a validation set of 200 points.

## Interview questions this covers

1. **Why do neural networks need non-linear activations?** Without them any stack of layers equals a single linear layer.
2. **Walk through backpropagation.** Forward pass storing each layer's `z` and `a`; at the output `delta = p − y`; then for each layer `dW = a_prev.T @ delta`, `db = sum(delta)`, `delta = (delta @ W.T) * f'(z_prev)`.
3. **How do you test a backprop implementation?** Gradient checking with central differences on a small network; relative error around 1e-7 or less.
4. **What are vanishing gradients, and how are they fixed?** Gradients shrink as they pass back through layers whose derivatives are below 1 (sigmoid's is at most 0.25). Fixes: ReLU-type activations, good initialisation (He or Xavier), batch normalisation, residual connections.
5. **Why not initialise all weights to zero?** Every neuron in a layer would get the same gradient and stay identical, so the layer behaves like one neuron.
6. **Why use bigger networks than the problem strictly needs?** They're easier to optimise: in step 1, 2 neurons can represent XOR but only trained successfully 27 times in 50, while 8 neurons succeeded every time. Regularisation and early stopping then control overfitting.
