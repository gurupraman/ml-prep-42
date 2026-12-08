# Day 1 explained: splitting data and catching overfitting

This note walks through every script in this folder: what each line does, why it's there, and what the output means. It ends with the interview questions this material answers.

## The question Day 1 answers

A model that scores well on the data it trained on can still fail on new data. How do you tell whether a model has learned a real pattern or just memorised its training set? You hold some data back, never let the model see it during training, and score the model on it. Day 1 builds that habit and shows what memorising looks like.

## Key ideas

**Train, validation and test sets.** The data is cut into three parts that never overlap.

| Set | Share | Used for |
| --- | --- | --- |
| Train | 60% | Fitting the model (the tree learns its splits here) |
| Validation | 20% | Comparing settings such as tree depth, and picking the best one |
| Test | 20% | One final score at the very end, for a number you can trust |

If you pick settings by looking at test scores, the test set has influenced the model, and its score becomes optimistic. The validation set takes that job so the test set stays untouched.

**Stratified split.** `stratify=y` keeps the class mix the same in every part. Iris has 50 flowers of each of 3 species, so every split ends up exactly one-third of each. Without it, a random split could, for example, put few of one species in the test set and make the score misleading.

**`random_state`.** Splits and trees involve randomness. Fixing the seed (42 here) makes every run produce the same numbers, so results can be compared and reproduced.

**Decision tree.** A tree asks a series of yes/no questions about the features ("is petal length below 2.45 cm?") and ends in a leaf that predicts a class. `max_depth` caps how many questions can be asked in a row. More depth means a more detailed, more flexible model.

**Accuracy.** The share of predictions that are correct: `accuracy_score(y_true, y_pred)`.

**Underfitting and overfitting.**

| | Underfitting | Overfitting |
| --- | --- | --- |
| What happens | The model is too simple to capture the pattern | The model memorises noise in the training data |
| Train score | Low | Very high, often perfect |
| Validation score | Low | Noticeably lower than train |
| Also called | High bias | High variance |
| Fix | A more flexible model, better features | A simpler model, more data, regularisation (here: smaller `max_depth`) |

The gap between train and validation accuracy is the quickest sign of overfitting.

## Step 1: `step1_split.py`

```python
X, y = load_iris(return_X_y=True)
```
Loads Iris as NumPy arrays. `X` has shape (150, 4): 150 flowers, 4 measurements each (sepal length and width, petal length and width). `y` holds the species as 0, 1 or 2.

```python
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
```
First cut: 20% becomes the test set and is set aside. The other 80% goes to `X_temp` and `y_temp`.

```python
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)
```
Second cut, on the remaining 80%. A quarter of 80% is 20% of the full data, so the final split is 60/20/20. Note `stratify=y_temp`: the second split stratifies on the labels it is actually splitting.

```python
np.bincount(labels)
```
Counts how many samples of each class are in a split. The output shows 30/30/30, 10/10/10 and 10/10/10, which confirms the stratification worked.

## Step 2: `step2_depth_sweep.py`

```python
for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=42)
    model.fit(X_train, y_train)
```
Trains a fresh tree for each depth from 1 to 10, always on the training set only.

```python
train_acc.append(accuracy_score(y_train, model.predict(X_train)))
val_acc.append(accuracy_score(y_val, model.predict(X_val)))
```
Scores each tree twice: on the data it learned from, and on validation data it never saw.

```python
best_depth = depths[val_acc.index(max(val_acc))]
```
Picks the depth with the highest validation accuracy. The test set is not involved.

**What happened.** Training accuracy hit 1.000 at depth 4, and the tree stopped growing at 5 leaves no matter how much depth it was allowed. Validation accuracy stayed at 0.933. Iris is clean and nearly separable, so once every training flower is classified correctly there is nothing left to split. There's no noise to memorise, so deeper trees can't overfit. This is why Step 3 uses noisy data.

## Step 3: `step3_noisy_overfit.py`

```python
X, y = make_moons(n_samples=600, noise=0.35, random_state=42)
```
Generates 600 points in two interleaving half-moon shapes. `noise=0.35` jitters the points so the two classes overlap. No clean boundary exists, so a model that scores 100% on training data must be memorising noise.

The split and depth sweep work exactly as in Step 2, for depths 1 to 15.

```python
final = DecisionTreeClassifier(max_depth=best, random_state=42).fit(X_train, y_train)
deep = DecisionTreeClassifier(max_depth=None, random_state=42).fit(X_train, y_train)
```
Trains the tree chosen on validation, plus an unlimited tree for comparison, then scores both on the test set. This is the only time the test set is used.

```python
plt.axvline(best, ls="--", c="gray", label=f"best depth = {best}")
```
Marks the chosen depth on the chart, which is saved as `noisy_overfitting.png`.

**What happened.**

| Depth | Train | Validation | Gap |
| --- | --- | --- | --- |
| 1 | 0.800 | 0.775 | +0.025 |
| 2 | 0.875 | 0.867 | +0.008 |
| 7 | 0.958 | 0.758 | +0.200 |
| 12 | 1.000 | 0.775 | +0.225 |

- Depth 1 underfits: both scores are low.
- Depths 2–4 are the sweet spot: train and validation are close and validation is highest.
- From depth 5, training accuracy keeps climbing to 1.000 while validation drops. The tree is learning noise.
- On the test set, the depth-2 tree scored 0.900 and the unlimited tree (12 levels, 49 leaves) scored 0.867. The simpler tree generalises better.

The validation curve jumps around between depths 5 and 8. With 120 validation rows, one prediction changes accuracy by about 0.008, so small differences are partly luck. K-fold cross-validation, which averages scores over several splits, gives a steadier choice. That's coming in later days.

## Interview questions this covers

1. **Why do you need a separate validation set?** Choosing settings by looking at test scores leaks information from the test set into the model, so the test score stops being an honest estimate.
2. **What does `stratify` do and when does it matter?** It keeps class proportions equal across splits. It matters most with imbalanced classes or small datasets.
3. **How do you spot overfitting?** A large gap between training and validation scores, especially training near 100% with validation much lower.
4. **Explain the bias-variance trade-off with decision trees.** Shallow trees have high bias and underfit. Deep trees have high variance and fit noise. Depth controls the trade-off, and the best value is chosen on validation data.
5. **Why didn't the tree overfit Iris?** The data is clean and almost perfectly separable, so a small tree classifies every training point correctly and has nothing left to memorise.
6. **How would you make the depth choice more reliable?** Use k-fold cross-validation and average the scores across folds.
