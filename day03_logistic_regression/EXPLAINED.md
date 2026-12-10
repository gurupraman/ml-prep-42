# Day 3 explained: logistic regression, imbalanced data and the decision threshold

## The ideas

**Logistic regression** is linear regression with one extra step. It computes the same weighted sum, `z = X @ w + b`, then squashes it through the **sigmoid** function:

```
p = 1 / (1 + exp(-z))
```

The sigmoid turns any number into a value between 0 and 1, which we read as the probability that the row belongs to class 1. A large positive `z` gives a probability near 1; a large negative `z` gives one near 0.

**Log loss** (binary cross-entropy) replaces mean squared error:

```
loss = -mean( y * log(p) + (1 - y) * log(1 - p) )
```

If the true label is 1 and the model says p = 0.99, the loss is tiny. If it says p = 0.01, the loss is huge. Log loss punishes confident wrong answers hard, which is what we want from a probability.

**The gradient** comes out almost the same as Day 2:

```
dLoss/dw = X.T @ (p - y) / n
dLoss/db = mean(p - y)
```

So the gradient descent loop is nearly identical. Only the prediction (`sigmoid`) and the loss change.

**The decision threshold** turns a probability into a yes or no. scikit-learn's `predict()` uses 0.5. That is a default, not a law. Lowering it makes the model say "yes" more often: it catches more real positives (higher **recall**) but raises more false alarms (lower **precision**).

**Precision and recall**:

- Precision: of everything the model flagged, how much was really positive? `TP / (TP + FP)`
- Recall: of all the real positives, how many did the model catch? `TP / (TP + FN)`
- F1: one number that balances the two, `2 * P * R / (P + R)`

## Step 1: `step1_logistic_gd.py`

1,000 rows, 4 features, two classes. Features are scaled on the training set only.

```python
p = sigmoid(X @ w + b)
error = p - y
w -= lr * (X.T @ error) / n
b -= lr * error.mean()
```

After 3,000 epochs at learning rate 0.5:

| | w1 | w2 | w3 | w4 | b |
| --- | --- | --- | --- | --- | --- |
| My gradient descent | 0.227 | 4.406 | 0.526 | 0.931 | -0.131 |
| scikit-learn (no penalty) | 0.229 | 4.405 | 0.526 | 0.930 | -0.131 |

Log loss falls from 0.592 to 0.202, and both models score 90.5% on the test set. I used `C=np.inf` in scikit-learn because its `LogisticRegression` adds an L2 penalty by default; with the penalty on, the weights would not match.

## Step 2: `step2_imbalance_threshold.py`

5,000 rows where only about 5% are positive, like fraud, churn or a rare defect. The data is split 60/20/20 with `stratify=y` so every split keeps the same 5%.

**Validation results**

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Always predict 0 | 0.947 | 0.000 | 0.000 | 0.000 |
| Logistic regression, threshold 0.5 | 0.945 | 0.375 | 0.057 | 0.098 |

The model at 0.5 is *less* accurate than a model that always says no, and it misses about 94% of the positives. Accuracy hides that completely.

The script then tries thresholds from 0.05 to 0.95 on the validation set and keeps the one with the best F1: **0.2**.

**Test results (checked once)**

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Always predict 0 | 0.947 | 0.000 | 0.000 | 0.000 |
| Threshold 0.5 | 0.945 | 0.250 | 0.019 | 0.035 |
| Threshold 0.2 (chosen on validation) | 0.938 | 0.404 | 0.358 | 0.380 |

The test set has 53 positives. At 0.5 the model caught 1 of them. At 0.2 it caught 19, while raising 28 false alarms. Accuracy went *down* slightly, from 94.5% to 93.8%, even though the model became far more useful.

Confusion matrices on test (TN, FP, FN, TP):

- Threshold 0.5: 944, 3, 52, 1
- Threshold 0.2: 919, 28, 34, 19

`threshold_tradeoff.png` shows precision falling and recall rising as the threshold drops.

Which threshold is "right" depends on the cost of each mistake. For fraud, a missed case may cost far more than a false alarm, so a low threshold makes sense. For a spam filter that hides real email, false alarms are the expensive mistake. The threshold is a business decision, chosen on validation data.

This model is still weak: 64% of positives are missed even at 0.2. Better features or a stronger model would help. The point of today was to stop trusting accuracy and the 0.5 default.

## Interview questions this covers

1. **Why not use MSE for logistic regression?** With a sigmoid, MSE gives a non-convex loss with weak gradients when the model is confidently wrong. Log loss is convex for logistic regression and penalises confident mistakes strongly.
2. **Derive the gradient of log loss.** `X.T @ (sigmoid(Xw + b) - y) / n`. The sigmoid's derivative cancels neatly with the log.
3. **Your classifier has 95% accuracy. Is it good?** Check the base rate first. If 95% of rows are one class, it may have learned nothing.
4. **Precision vs recall: which matters more?** Depends on the cost of false positives vs false negatives in the product.
5. **How do you choose a decision threshold?** On the validation set, against a metric that reflects the business cost (F1, recall at a fixed precision, expected cost), then confirm once on test.
6. **Other ways to handle imbalance?** `class_weight="balanced"`, resampling (over- or under-sampling), and metrics like PR-AUC instead of accuracy.
