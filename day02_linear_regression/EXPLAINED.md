# Day 2 explained: linear regression with gradient descent

This file walks through the three scripts in this folder: what each line does, what the results mean, and the interview questions they prepare you for.

## The ideas

**Linear regression** predicts a number as a weighted sum of the inputs plus a constant:

```
y_hat = w1*x1 + w2*x2 + ... + wd*xd + b      (in NumPy: X @ w + b)
```

Training means finding the weights `w` and bias `b` that make the predictions as close as possible to the real `y`.

**Mean squared error (MSE)** measures "how close". For every row, take the error (prediction minus truth), square it, and average:

```
MSE = mean((y_hat - y) ** 2)
```

Squaring makes every error positive and punishes big misses more than small ones.

**Gradient descent** finds the weights step by step. The gradient tells you which direction increases the loss fastest, so you move a small step the other way:

```
w = w - learning_rate * dMSE/dw
b = b - learning_rate * dMSE/db
```

For MSE the gradients are:

```
dMSE/dw = (2/n) * X.T @ (y_hat - y)
dMSE/db = (2/n) * sum(y_hat - y)
```

`X.T @ error` adds up, for each feature, how much that feature's values line up with the errors. A feature that is large whenever the prediction is too high gets its weight pushed down.

**Learning rate** is the step size. Too small and training crawls. Too big and every step overshoots the minimum, so the loss grows instead of shrinking.

**The normal equation** solves linear regression in one shot with linear algebra (`np.linalg.lstsq`). It is exact, but it gets slow when there are very many features, and it does not carry over to models like neural networks. Gradient descent does, which is why it is worth building by hand.

**Ridge and Lasso** add a penalty on the size of the weights to the loss:

- Ridge (L2) adds `alpha * sum(w ** 2)`. It shrinks all weights toward zero but rarely makes any exactly zero.
- Lasso (L1) adds `alpha * sum(|w|)`. It pushes weak weights all the way to zero, so it also picks features for you.

`alpha` controls how strong the penalty is. It is a hyperparameter, so it is chosen on the validation set, the same way tree depth was on Day 1.

## Step 1: `step1_gradient_descent.py`

```python
true_w = np.array([4.0, -3.0, 2.0]); true_b = 7.0
X = rng.normal(size=(n, 3))
y = X @ true_w + true_b + rng.normal(scale=1.0, size=n)
```

We build data where we already know the right answer, plus noise with standard deviation 1. That lets us check whether training actually works. Because the noise has variance 1, the best possible MSE is about 1.0.

```python
y_pred = X @ w + b
error = y_pred - y
grad_w = (2 / n) * (X.T @ error)
grad_b = (2 / n) * error.sum()
w -= lr * grad_w
b -= lr * grad_b
```

One epoch is one pass over all 500 rows: predict, measure the error, compute the gradients, take a step. `X` has shape (500, 3), `error` has shape (500,), so `X.T @ error` has shape (3,): one gradient per weight.

```python
theta = np.linalg.lstsq(Xb, y, rcond=None)[0]
```

The closed-form answer. `Xb` adds a column of ones so the bias is learned as one more weight.

**Result**

| | w1 | w2 | w3 | b |
| --- | --- | --- | --- | --- |
| True | 4.000 | -3.000 | 2.000 | 7.000 |
| Gradient descent (200 epochs, lr 0.1) | 3.911 | -2.978 | 2.039 | 6.843 |
| Normal equation | 3.911 | -2.978 | 2.039 | 6.843 |

Gradient descent and the normal equation agree to three decimals. Neither recovers the true weights exactly, because 500 noisy rows only pin them down approximately. The loss falls from 48.60 after the first epoch to 0.993, right at the noise floor of about 1.0.

## Step 2: `step2_learning_rate.py`

Same data, same model, four learning rates, 100 epochs each.

| Learning rate | Result after 100 epochs |
| --- | --- |
| 0.001 | MSE 50.78. Barely moved. |
| 0.01 | MSE 2.41. Still on its way down. |
| 0.1 | MSE 0.993. Converged. |
| 1.1 | Diverged after 16 epochs. The loss exploded. |

With lr 1.1 each step is so large that it jumps past the minimum to a point further away than where it started, and every step after that makes it worse. When training loss goes up or turns into `nan`, the learning rate is the first thing to check.

## Step 3: `step3_sklearn_compare.py`

**Part A** fits scikit-learn's `LinearRegression` on the step 1 data. Its weights match the hand-written gradient descent exactly: 3.911, -2.978, 2.039 and bias 6.843.

**Part B** is a harder case: 150 rows, 30 features, and only 5 of them actually affect `y` (`make_regression(..., n_informative=5)`). It reuses the Day 1 split: 90 train, 30 validation, 30 test.

```python
scaler = StandardScaler().fit(X_train)
```

The scaler learns each feature's mean and spread from the training set only, then applies them to all three sets. Fitting it on all the data would leak information from validation and test into training. Scaling matters here because Ridge and Lasso penalise weights, and a weight's size depends on the units of its feature.

`best_alpha()` tries alphas from 0.01 to 100 and keeps the one with the lowest validation MSE.

**Result**

| Model | Alpha | Train MSE | Val MSE | Test MSE | Zero weights |
| --- | --- | --- | --- | --- | --- |
| LinearRegression | none | 113.7 | 364.7 | 462.6 | 0 of 30 |
| Ridge | 0.1 | 113.7 | 364.2 | 463.4 | 0 of 30 |
| Lasso | 3 | 206.1 | 253.9 | 342.8 | 24 of 30 |

Plain linear regression has 30 weights and only 90 rows to fit them, so it fits the training noise: low training error, much higher error on new data. Lasso kept 6 features, which include all 5 that matter (7, 13, 23, 26, 27) plus one weak extra (20). Its training error is higher, but its test error is about 26% lower.

Ridge chose the smallest alpha on the list, so it behaves almost exactly like plain regression here. Shrinking all 30 weights evenly does not help much when 25 of them should be zero. That is the case where Lasso wins. When most features carry a little signal, Ridge usually does better.

`coefficients.png` shows the weights: plain regression puts small non-zero weights on every useless feature, and Lasso flattens them.

## Interview questions this covers

1. **Derive the gradient of MSE with respect to w.** `(2/n) * X.T @ (X @ w + b - y)`.
2. **Your training loss is going up. What do you check first?** The learning rate. Then whether features are on very different scales.
3. **When would you use gradient descent over the normal equation?** With very many features, data that does not fit in memory (use mini-batch or stochastic gradient descent), or models with no closed-form solution.
4. **Ridge vs Lasso?** L2 shrinks all weights; L1 sets some to exactly zero and does feature selection. Elastic Net mixes both.
5. **Why scale features before Ridge or Lasso?** The penalty treats every weight the same, so a feature measured in large units would be penalised less than one measured in small units.
6. **Why fit the scaler on the training set only?** Fitting it on validation or test data leaks their statistics into training and makes the scores optimistic.
