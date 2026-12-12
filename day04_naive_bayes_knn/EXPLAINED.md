# Day 4 explained: Bayes' theorem, Naive Bayes, KNN and better metrics

## The ideas

**Bayes' theorem** turns "how likely is the evidence if the claim is true" into "how likely is the claim given the evidence":

```
P(A | B) = P(B | A) * P(A) / P(B)
```

`P(A)` is the **prior** (the base rate before seeing any evidence). Ignoring it is the most common probability mistake in ML and in life.

**Naive Bayes** applies the theorem to classification. For each class it computes `prior * likelihood of the features`, then picks the largest. The "naive" part is assuming the features are independent once you know the class, so the likelihood becomes a simple product. The assumption is almost never true, but the classifier often works anyway, and it is fast and needs little data.

**K-nearest neighbours (KNN)** has no training step. To classify a row, it finds the `k` closest training rows by distance and takes a majority vote. Because "closest" is a distance, every feature must be on a comparable scale.

**ROC-AUC vs PR-AUC.** Both summarise a classifier over every threshold.

- ROC plots true positive rate against false positive rate. The false positive rate divides by the number of negatives, which is huge on imbalanced data, so it stays small and the curve looks good.
- Precision-recall plots precision against recall. Precision only looks at what the model flagged, so false alarms show up immediately. A random model's PR-AUC equals the base rate, not 0.5.

## Step 1: `step1_base_rate.py`

A fraud detector catches 95% of fraud (sensitivity) and flags 5% of normal transactions by mistake. 5% of transactions are fraud.

```
P(flag)         = 0.95 * 0.05 + 0.05 * 0.95 = 0.095
P(fraud | flag) = 0.95 * 0.05 / 0.095       = 0.50
```

In counts, out of 1,000 transactions: 50 are fraud and 47.5 of those get flagged; 950 are normal and 47.5 of those get flagged too. Half the flags are false alarms. A simulation over 1,000,000 transactions gives 0.498.

The same detector at different base rates:

| Base rate | P(fraud given a flag) |
| --- | --- |
| 50% | 95.0% |
| 20% | 82.6% |
| 5% | 50.0% |
| 1% | 16.1% |
| 0.1% | 1.9% |

The rarer the event, the more of the flags are wrong, with exactly the same detector. This is why Day 3's model looked accurate while being nearly useless.

## Step 2: `step2_naive_bayes.py`

Gaussian Naive Bayes from scratch on scikit-learn's breast cancer dataset (30 features, 455 training rows, 114 test rows).

```python
self.priors = np.array([np.mean(y == c) for c in self.classes])
self.means  = np.array([X[y == c].mean(axis=0) for c in self.classes])
self.vars   = np.array([X[y == c].var(axis=0) for c in self.classes]) + eps
```

Fitting is just counting and averaging per class. Prediction adds the log prior to the sum of log Gaussian likelihoods:

```python
log_lik = -0.5 * np.sum(np.log(2 * np.pi * var) + (X - mu) ** 2 / var, axis=1)
```

Logs turn the product of 30 small probabilities into a sum, which avoids numbers so small they round to zero (underflow). The tiny `eps` added to the variances copies scikit-learn's `var_smoothing`.

Result: 93.9% test accuracy, and the predictions match scikit-learn's `GaussianNB` on 100% of test rows.

## Step 3: `step3_knn_scaling.py`

The wine dataset has 13 features on very different scales. In the training set alcohol runs from 11.03 to 14.83, while proline runs from 342 to 1,515. Distances are dominated by proline.

The script implements KNN with NumPy broadcasting:

```python
d = np.sqrt(((X_q[:, None, :] - X_tr[None, :, :]) ** 2).sum(axis=2))
nearest = np.argsort(d, axis=1)[:, :k]
```

`k` is chosen on the validation set (odd values 1 to 21), then the test set is checked once.

| Features | Best k | Test accuracy |
| --- | --- | --- |
| Raw | 1 | 69.4% |
| Standardised (`StandardScaler`, fit on train only) | 7 | 97.2% |

scikit-learn's `KNeighborsClassifier` gives the same 97.2%. The test set is small (36 wines), so each wine is about 2.8 points of accuracy, but the gap is far bigger than that noise.

## Step 4: `step4_roc_vs_pr.py`

The Day 3 imbalanced data again: 1,000 test rows, 53 positive (5.3%).

| Metric | Score | Random model |
| --- | --- | --- |
| ROC-AUC | 0.814 | 0.5 |
| PR-AUC (average precision) | 0.304 | 0.053 |

ROC-AUC says "good model". PR-AUC says the model is about 6x better than random but still flags many false alarms for every real positive, which matches what Day 3 found at the threshold level. On imbalanced problems (fraud, churn, rare defects), report PR-AUC alongside ROC-AUC.

`roc_vs_pr.png` shows both curves.

## Interview questions this covers

1. **A test is 95% accurate and comes back positive. What's the chance the person has the condition?** You can't answer without the base rate. Work it with counts out of 1,000.
2. **Why is Naive Bayes "naive"?** It assumes features are independent given the class. It still works well for text classification and as a fast baseline.
3. **Why use log probabilities?** Multiplying many small probabilities underflows to zero; summing logs doesn't.
4. **Does KNN need feature scaling? Does a decision tree?** KNN yes, because it uses distances. Trees no, because they split one feature at a time.
5. **How do you choose k?** On a validation set. Small k overfits (k=1 memorises noise), large k underfits.
6. **ROC-AUC or PR-AUC for fraud detection?** PR-AUC, because it focuses on the rare class and isn't flattered by easy negatives.
