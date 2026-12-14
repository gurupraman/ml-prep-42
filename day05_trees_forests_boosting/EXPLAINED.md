# Day 5 explained: decision trees, random forests, boosting and the feature importance trap

## The ideas

**A decision tree** asks a series of yes/no questions about the features ("is worst radius above 16.8?") and predicts from the leaf it lands in. At each node it picks the split that makes the child nodes purest (lowest Gini impurity or entropy). Grown with no limit, a tree keeps splitting until every training row is classified correctly, which means it memorises noise. Day 1 showed this with `max_depth`.

**A single tree has high variance.** Change which rows it trains on and the tree can change shape completely.

**A random forest** averages many trees built to be different from each other:

- **Bagging:** each tree trains on a bootstrap sample, the same number of rows drawn with replacement, so about 63% of the unique rows.
- **Random feature subsets:** each split only considers a random subset of features (`max_features="sqrt"` by default for classification), so trees don't all latch onto the same strongest feature.

Each tree is still noisy, but their errors are partly independent, so the average is far more stable.

**Gradient boosting** builds trees one after another instead of in parallel. Each new small tree is fitted to the mistakes (the gradient of the loss) of the trees so far, and added with a small weight (the learning rate). Forests reduce variance; boosting mainly reduces bias. XGBoost, LightGBM and CatBoost are fast, regularised versions of this idea and usually win on tabular data.

**Feature importance** comes in two common kinds:

- **Impurity importance (MDI)**, scikit-learn's default `feature_importances_`: the total impurity decrease from every split on that feature, computed on the training data.
- **Permutation importance:** shuffle one feature in held-out data and measure how much the score drops. If the model never really needed the feature, shuffling it changes nothing.

## Step 1: `step1_compare_models.py`

Breast cancer data, 20 different random 80/20 splits, three models.

| Model | Mean accuracy | Std | Worst split | Best split |
| --- | --- | --- | --- | --- |
| Decision tree (no depth limit) | 0.930 | 0.029 | 0.877 | 0.974 |
| Random forest (300 trees) | 0.966 | 0.015 | 0.939 | 0.991 |
| Gradient boosting (300 trees) | 0.968 | 0.014 | 0.930 | 0.991 |

The forest is about 3.6 points more accurate than a single tree on average, and its spread across splits is half as wide. On an unlucky split the single tree drops to 87.7%; the forest's worst is 93.9%. Boosting matches the forest here. On a small, clean dataset like this one there isn't much bias left for boosting to remove.

## Step 2: `step2_forest_from_scratch.py`

A random forest built by hand from scikit-learn's `DecisionTreeClassifier`:

```python
idx = rng.integers(0, len(X_tr), len(X_tr))                          # bootstrap sample
tree = DecisionTreeClassifier(max_features="sqrt", random_state=i)   # random features per split
```

Prediction averages the trees' probabilities and thresholds at 0.5.

| Model | Test accuracy |
| --- | --- |
| Single tree | 0.939 |
| My forest, 1 tree | 0.912 |
| My forest, 5 trees | 0.956 |
| My forest, 25 trees | 0.947 |
| My forest, 100 trees | 0.956 |
| My forest, 300 trees | 0.947 |
| scikit-learn forest, 300 trees | 0.947 |

One bootstrapped tree is worse than a normal tree, because it sees fewer unique rows and fewer features per split. Five already beat it. Past that, the test set (114 rows, about 0.9 points per row) is too small to separate 25 from 300 trees; the gain from more trees is stability, which step 1 measures. At 300 trees the hand-built forest matches scikit-learn exactly.

## Step 3: `step3_importance_trap.py`

A churn-style dataset of 5,000 customers. Churn depends on contract type (3 values), tech support, auto-pay and senior status (yes/no each), and slightly on plan type (4 values). One extra column is random numbers with no link to churn.

**Default forest (trees grown until every leaf is pure)**

| Feature | Impurity importance (train) | Permutation importance (test) |
| --- | --- | --- |
| RANDOM NOISE | **0.679** | 0.014 |
| contract | 0.166 | 0.090 |
| plan | 0.047 | 0.013 |
| auto_pay | 0.039 | 0.025 |
| tech_support | 0.035 | 0.019 |
| senior | 0.034 | 0.023 |

Train accuracy 100%, test accuracy 69.4%. The forest gave the random column two-thirds of all importance, four times more than contract type, which is the real main driver.

Why: the real features have only 2 to 4 distinct values, so they offer a handful of possible splits. Once those are used up, a fully grown tree still has impure leaves, and the only way to keep splitting is the continuous column with thousands of distinct values. Every one of those splits fits training noise, and impurity importance adds them all up.

**Forest with `min_samples_leaf=50`**

| Feature | Impurity importance (train) | Permutation importance (test) |
| --- | --- | --- |
| contract | 0.561 | 0.116 |
| auto_pay | 0.132 | 0.023 |
| tech_support | 0.114 | 0.034 |
| senior | 0.110 | 0.024 |
| RANDOM NOISE | 0.045 | 0.002 |
| plan | 0.038 | 0.004 |

Train accuracy 76.0%, test accuracy 76.9%: 7.5 points better on new data. Requiring at least 50 rows per leaf stops the trees from chasing individual noisy rows. The noise column falls to 4.5% of impurity importance and about zero permutation importance. Plan type is low too, which is correct, because its real effect in the data is small.

Two fixes, both worth using:

1. Check permutation importance on held-out data, not just `feature_importances_`.
2. Stop trees from growing to purity on noisy data (`min_samples_leaf`, `max_depth`), and tune that on validation data.

`importance_trap.png` shows the three importance views side by side.

## Interview questions this covers

1. **Why does a random forest beat a single decision tree?** Averaging many decorrelated trees reduces variance; bootstrapping and random feature subsets make the trees different.
2. **Bagging vs boosting?** Bagging trains models in parallel on resampled data and averages them, reducing variance. Boosting trains them in sequence, each fixing the last one's errors, reducing bias.
3. **Can feature importance be trusted?** Impurity importance is computed on training data and is biased toward high-cardinality features. Use permutation importance on held-out data, or SHAP, and sanity-check with a random column.
4. **What does `min_samples_leaf` do?** Sets the fewest rows a leaf can hold. Larger values make smoother, less overfit trees.
5. **Does a tree-based model need feature scaling?** No. Splits compare one feature against a threshold, so the scale doesn't matter (unlike KNN on Day 4).
6. **Why do XGBoost and LightGBM usually win on tabular data?** Boosting with regularisation, shrinkage, column subsampling and efficient split finding; they handle mixed feature types and missing values well.
