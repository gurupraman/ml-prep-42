# Day 7 explained: data leakage, Pipelines, PCA and a first project

Day 7 is the review day for Days 1–6. It adds the two things that hold a real project together, a Pipeline and an honest evaluation, plus PCA (Hands-On ML chapter 8). Step 4 runs every model from the first six days through the same process.

## The ideas

**Data leakage** is when information from the rows you evaluate on reaches the model during training. The score goes up and the model doesn't get any better; it fails later on real data. The common causes:

- fitting a scaler, imputer, PCA or feature selector on all rows before splitting or cross-validating
- choosing features or hyperparameters by looking at the test set
- features that are only known after the thing you're predicting (a "refund issued" column in a churn model)
- near-duplicate rows, or the same customer, in both train and test

**A Pipeline** chains preprocessing steps and a model into one object with `fit` and `predict`. When you pass a Pipeline to `cross_val_score`, every step is re-fit on the training folds only, in every fold. It also means the exact same transformations run at prediction time, which removes a whole class of training/serving bugs.

**PCA (principal component analysis)** finds the directions along which the data varies most, and projects the data onto the top `k` of them. Uses: compressing data, speeding up models, removing noise and plotting high-dimensional data in 2D. How it works:

1. centre each feature
2. take the SVD of the centred matrix, `Xc = U S Vt`; the rows of `Vt` are the principal directions
3. component `i` explains `S_i² / (n − 1)` of the variance
4. project with `Z = Xc @ Vt[:k].T`; reconstruct with `Z @ Vt[:k] + mean`

PCA is unsupervised: it keeps the directions with the most variance, which are not always the ones that matter for the label. Scale features first when they are in different units.

**The project checklist** (Hands-On ML Appendix B), in short: frame the problem and the metric, get the data, hold out a test set early, explore, prepare the data in reusable functions, shortlist models with cross-validation, tune, score once on the test set, then launch, monitor and maintain.

## Step 1: `step1_leakage_on_noise.py`

Random data: 100 rows, 10,000 random features and random 0/1 labels. Nothing can be learned, so honest accuracy on new data is about 50%.

| Method | 5-fold CV accuracy |
| --- | --- |
| Select the top 20 features using all rows, then cross-validate | 0.870 |
| Pipeline: select the top 20 inside each training fold | 0.470 |

Over 20 different random datasets the leaky version averaged 0.913 (never below 0.86) and the Pipeline version averaged 0.526 (between 0.41 and 0.64).

With 10,000 random features and only 100 rows, some features line up with the labels by chance. When selection uses all 100 rows, it picks exactly the features that happen to match the validation rows too, and cross-validation rewards that. Inside the Pipeline, the features chosen on 80 training rows have no relationship with the other 20, so the score falls to coin-flip level. This example is from *The Elements of Statistical Learning*, section 7.10.2, "the wrong and right way to do cross-validation".

The same thing happens on a smaller scale with scaling or PCA fitted on all rows. It is rarely this dramatic, but the rule is the same: anything that learns from the data goes inside the Pipeline.

`leakage_on_noise.png` plots both scores for all 20 datasets.

## Step 2: `step2_pca_from_scratch.py`

PCA in about ten lines of NumPy on the digits dataset (1,797 images, 8x8 pixels, so 64 features).

```python
self.mean_ = X.mean(axis=0)
_, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
var = S**2 / (len(X) - 1)
self.components_ = Vt[: self.n_components]
```

The variance ratios match scikit-learn to four decimals (0.1489, 0.1362, 0.1179, 0.0841, 0.0578), and the directions are the same up to sign. Signs can flip because `v` and `−v` describe the same direction.

| Share of variance | Components needed (of 64) |
| --- | --- |
| 80% | 13 |
| 90% | 21 |
| 95% | 29 |
| 99% | 41 |

Reconstruction error (mean squared, pixel values 0–16): 13.42 with 2 components, 4.91 with 10, 1.82 with 21, 0.85 with 29 and 0.19 with 41.

## Step 3: `step3_pca_accuracy.py`

Pipeline: `StandardScaler → PCA(k) → LogisticRegression`, 5-fold CV on digits.

| Components | 2 | 5 | 10 | 15 | 20 | 30 | 40 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CV accuracy | 0.540 | 0.811 | 0.884 | 0.937 | 0.942 | 0.954 | 0.963 | 0.969 |

Two components give 54%: fine for a scatter plot, far too little to model with. Accuracy keeps rising slowly, and 40 components are needed to get within one point of using all 64. "Keep 95% of the variance" (29 components here) is a reasonable default, but it is a rule about variance, not accuracy. Check accuracy with cross-validation. On data this small, PCA saves no meaningful training time (every run took about 0.1 seconds), so here it costs accuracy for nothing. It pays off when there are thousands of features or the model is slow.

`pca_accuracy.png` plots the curve.

## Step 4: `step4_model_shootout.py`

A small end-to-end project on the breast cancer dataset (569 tumours, 30 features, 37% malignant), with malignant as the positive class.

1. Hold out 20% as a test set (114 rows), stratified, and leave it alone.
2. Wrap each model in a Pipeline, with `StandardScaler` for the models that need it (logistic regression, KNN, SVM).
3. Compare with repeated stratified 5-fold CV on the 455 training rows: 5 repeats, so 25 scores per model.
4. Pick the best by ROC-AUC, then score it once on the test set.

| Model | CV ROC-AUC | CV recall |
| --- | --- | --- |
| Logistic regression (Day 3) | 0.995 ± 0.006 | 0.954 |
| SVM, RBF kernel (Day 6) | 0.994 ± 0.006 | 0.947 |
| Gradient boosting (Day 5) | 0.990 ± 0.008 | 0.924 |
| Random forest (Day 5) | 0.989 ± 0.010 | 0.929 |
| Naive Bayes (Day 4) | 0.987 ± 0.009 | 0.893 |
| KNN, k=7 (Day 4) | 0.985 ± 0.014 | 0.916 |
| Decision tree, depth 4 (Day 1) | 0.908 ± 0.038 | 0.885 |

Test set, scored once with logistic regression: ROC-AUC 0.996 and recall 0.929, catching 39 of 42 malignant tumours with 3 missed and 1 false alarm.

The top six models are within about one standard deviation of each other, so the ranking among them is not reliable. With differences this small, I'd pick the simplest one, which is also the easiest to explain: logistic regression. The single tree is clearly worse, as Day 5 showed. For a cancer screen, three missed tumours matter more than one false alarm, so the next step would be lowering the threshold on validation data, as on Day 3.

## Interview questions this covers

1. **What is data leakage? Give examples.** Information from evaluation data reaching training: preprocessing fit on all rows, features chosen on the test set, features from the future, duplicates across splits.
2. **Why should a scaler or PCA be fit on the training set only?** Fitting on everything leaks the test set's statistics into training. Put them in a Pipeline so cross-validation re-fits them per fold.
3. **How does PCA work, and how do you choose the number of components?** Centre, SVD, keep the top directions. Choose by explained variance (often 95%) or, better, by cross-validated performance of the downstream model.
4. **Is PCA supervised? What can go wrong?** No. It keeps high-variance directions, which might not be the ones that predict the label. It also needs scaled features and makes features harder to interpret.
5. **How do you compare models fairly?** Same folds, same metric, repeated CV, and look at the spread, not just the mean. Score the chosen model once on a held-out test set.
6. **Two models score 0.995 and 0.994. Which do you ship?** They're tied within noise; choose on simplicity, latency, interpretability and maintenance cost.
