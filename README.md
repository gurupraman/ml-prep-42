# ml-prep-42

Daily ML engineering practice: classical ML, deep learning, recommender systems and MLOps, built from scratch.

## Day 1: overfitting and the train / validation / test split

Folder: `day01_overfitting/`. For a line-by-line walkthrough of the code, the concepts and the interview questions it covers, read [`EXPLAINED.md`](day01_overfitting/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| 1 | `step1_split.py` | A stratified 60/20/20 train / validation / test split on Iris |
| 2 | `step2_depth_sweep.py` | Decision trees of depth 1–10 on Iris. Iris is clean and separable, so the tree stops at 5 leaves and never overfits. |
| 3 | `step3_noisy_overfit.py` | On noisy two-moons data, training accuracy rises to 1.0 while validation accuracy drops after depth 4. Depth is chosen on validation; test is used once. |

Step 3 results (600 samples, noise 0.35):

| Model | Train acc | Validation acc | Test acc |
| --- | --- | --- | --- |
| Depth 2 (chosen on validation) | 0.875 | 0.867 | 0.900 |
| Unlimited depth (12 levels, 49 leaves) | 1.000 | 0.775 | 0.867 |

![Depth vs accuracy on noisy data](day01_overfitting/noisy_overfitting.png)

**Takeaways**

- A depth-1 tree underfits (high bias); an unlimited tree memorises noise (high variance).
- Pick hyperparameters on the validation set and touch the test set once, or the test score turns optimistic.
- With small validation sets one prediction moves accuracy by about 1%, so k-fold cross-validation gives a steadier choice.

## Day 2: linear regression with gradient descent

Folder: `day02_linear_regression/`. Walkthrough and interview questions: [`EXPLAINED.md`](day02_linear_regression/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| 1 | `step1_gradient_descent.py` | Linear regression trained with gradient descent in plain NumPy, checked against the normal equation |
| 2 | `step2_learning_rate.py` | Learning rates 0.001, 0.01, 0.1 and 1.1 on the same data: too slow, slow, converged, diverged |
| 3 | `step3_sklearn_compare.py` | My version vs scikit-learn's `LinearRegression`, then `Ridge` and `Lasso` on 30 features where only 5 matter |

Step 1: gradient descent (200 epochs, lr 0.1) and the normal equation both give weights 3.911, -2.978, 2.039 and bias 6.843 (true values 4, -3, 2 and 7). Loss falls to 0.993, the noise floor.

Step 3, part B (90 train / 30 validation / 30 test, alpha chosen on validation):

| Model | Alpha | Train MSE | Val MSE | Test MSE | Zero weights |
| --- | --- | --- | --- | --- | --- |
| LinearRegression | none | 113.7 | 364.7 | 462.6 | 0 of 30 |
| Ridge | 0.1 | 113.7 | 364.2 | 463.4 | 0 of 30 |
| Lasso | 3 | 206.1 | 253.9 | 342.8 | 24 of 30 |

![Learning rates](day02_linear_regression/learning_rates.png)

![Coefficients: LinearRegression vs Lasso](day02_linear_regression/coefficients.png)

**Takeaways**

- The MSE gradient is `(2/n) * X.T @ error`. Writing it once by hand makes every optimizer that follows easier to read.
- If training loss rises or turns into `nan`, check the learning rate first.
- With many features and few rows, Lasso drops the useless ones and generalises better. Lasso kept all 5 real features plus one extra.
- Fit the scaler on training data only.

## Day 3: logistic regression, imbalanced data and the decision threshold

Folder: `day03_logistic_regression/`. Walkthrough and interview questions: [`EXPLAINED.md`](day03_logistic_regression/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| 1 | `step1_logistic_gd.py` | Logistic regression with sigmoid, log loss and gradient descent in plain NumPy, matching scikit-learn's weights to about two decimals |
| 2 | `step2_imbalance_threshold.py` | On data with 5% positives, accuracy hides a model that misses almost every positive. The threshold is tuned on validation and checked once on test. |

Step 2, test set (53 positives out of 1,000 rows):

| Model | Accuracy | Precision | Recall | Positives caught |
| --- | --- | --- | --- | --- |
| Always predict 0 | 0.947 | 0.000 | 0.000 | 0 |
| Threshold 0.5 | 0.945 | 0.250 | 0.019 | 1 |
| Threshold 0.2 (chosen on validation) | 0.938 | 0.404 | 0.358 | 19 |

![Precision and recall vs threshold](day03_logistic_regression/threshold_tradeoff.png)

**Takeaways**

- Logistic regression is linear regression plus a sigmoid, trained with log loss. The gradient keeps the same shape.
- On imbalanced data, compare against the "always predict the majority class" baseline before trusting accuracy.
- 0.5 is a default. Pick the threshold on validation, based on what each kind of mistake costs.

## Day 4: Bayes' theorem, Naive Bayes, KNN and better metrics

Folder: `day04_naive_bayes_knn/`. Walkthrough and interview questions: [`EXPLAINED.md`](day04_naive_bayes_knn/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| 1 | `step1_base_rate.py` | A 95%-sensitive fraud detector at a 5% base rate: half its flags are false alarms. Checked with Bayes' theorem and a 1M-row simulation |
| 2 | `step2_naive_bayes.py` | Gaussian Naive Bayes from scratch; 93.9% test accuracy, same predictions as scikit-learn on every test row |
| 3 | `step3_knn_scaling.py` | KNN from scratch on the wine data: 69.4% on raw features, 97.2% after `StandardScaler` |
| 4 | `step4_roc_vs_pr.py` | On 5%-positive data, ROC-AUC 0.814 vs PR-AUC 0.304 for the same model |

![ROC vs precision-recall](day04_naive_bayes_knn/roc_vs_pr.png)

**Takeaways**

- Always ask for the base rate. The same detector's flags go from 95% right to 2% right as the event gets rarer.
- Scale features before any distance-based model.
- On imbalanced data, report PR-AUC; ROC-AUC is flattered by the easy negatives.

## Day 5: decision trees, random forests, boosting and the feature importance trap

Folder: `day05_trees_forests_boosting/`. Walkthrough and interview questions: [`EXPLAINED.md`](day05_trees_forests_boosting/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| 1 | `step1_compare_models.py` | Tree vs random forest vs gradient boosting over 20 random splits: the forest is 3.6 points better on average with half the spread |
| 2 | `step2_forest_from_scratch.py` | A random forest built by hand from bootstrapped trees; at 300 trees it matches scikit-learn's 94.7% |
| 3 | `step3_importance_trap.py` | A default forest gives a column of random numbers 68% of all feature importance. Permutation importance and `min_samples_leaf=50` fix it, and test accuracy rises from 69.4% to 76.9% |

![Feature importance trap](day05_trees_forests_boosting/importance_trap.png)

**Takeaways**

- Forests reduce variance by averaging decorrelated trees; boosting reduces bias by fixing errors in sequence.
- `feature_importances_` is measured on training data and favours high-cardinality columns. Check permutation importance on held-out data.
- Add a random column as a sanity check: any feature ranked below it isn't earning its place.

## Day 6: K-Means, DBSCAN and support vector machines

Folder: `day06_svm_clustering/`. Walkthrough and interview questions: [`EXPLAINED.md`](day06_svm_clustering/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| 1 | `step1_kmeans_on_noise.py` | K-Means finds 4 balanced clusters in pure random noise. Its silhouette (0.416) matches a random reference (0.409); real blobs score 0.750 |
| 2 | `step2_kmeans_from_scratch.py` | Lloyd's algorithm from scratch; 4 of 10 random starts hit a local minimum with 2.8x the error; the best matches scikit-learn exactly |
| 3 | `step3_svm_kernels.py` | Two rings: linear SVM 60.8%, polynomial and RBF kernels 100%, and so does a linear SVM with one hand-made radius feature |
| 4 | `step4_kmeans_vs_dbscan.py` | Two moons: K-Means ARI 0.466, DBSCAN 1.000 |

![K-Means vs DBSCAN](day06_svm_clustering/kmeans_vs_dbscan.png)

**Takeaways**

- K-Means always returns k clusters. Check the silhouette against random reference data before believing them.
- Run K-Means from several starts; one bad start can more than double the error.
- Kernels let linear models draw curved boundaries; DBSCAN finds clusters of any shape.

## Day 7: data leakage, Pipelines, PCA and a first project

Folder: `day07_project1_pipelines/`. Walkthrough and interview questions: [`EXPLAINED.md`](day07_project1_pipelines/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| 1 | `step1_leakage_on_noise.py` | Pure noise with random labels scores 0.870 when features are selected before cross-validation, and 0.470 when selection sits inside a Pipeline (0.913 vs 0.526 over 20 datasets) |
| 2 | `step2_pca_from_scratch.py` | PCA with NumPy's SVD on digits, matching scikit-learn; 29 of 64 components keep 95% of the variance |
| 3 | `step3_pca_accuracy.py` | Scaler, PCA and logistic regression in a Pipeline: 2 components give 0.540, 40 get within a point of all 64 (0.969) |
| 4 | `step4_model_shootout.py` | Every model from Days 1–6 in Pipelines with repeated 5-fold CV on breast cancer; logistic regression wins (CV ROC-AUC 0.995), test scored once: 0.996, 39 of 42 malignant caught |

![Leakage on pure noise](day07_project1_pipelines/leakage_on_noise.png)

**Takeaways**

- Anything that learns from data (scaling, imputation, PCA, feature selection) goes inside the Pipeline, or cross-validation lies.
- Choose the number of PCA components by the model's cross-validated score, not only by explained variance.
- When models are tied within the CV spread, ship the simplest one.

## Day 8: neural networks and backpropagation from scratch

Folder: `day08_neural_nets/`. Walkthrough and interview questions: [`EXPLAINED.md`](day08_neural_nets/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| – | `mlp.py` | A fully connected network in NumPy (about 80 lines) with hand-written backpropagation |
| 1 | `step1_xor.py` | Logistic regression scores 50% on XOR. One hidden layer solves it, but 2 neurons only train successfully in 27 of 50 random starts; 8 neurons succeed in 50 of 50 |
| 2 | `step2_gradient_check.py` | Backprop matches numerical gradients to about 1e-8 for tanh, sigmoid and ReLU; a planted bug shows up at 0.54 |
| 3 | `step3_train_moons.py` | My 2-16-16-1 network on make_moons: test 0.935, same as scikit-learn's MLPClassifier (99% of predictions agree); logistic regression 0.885 |
| 4 | `step4_what_changes_training.py` | 8 hidden layers with sigmoid: the first layer's gradient is about 8,000x smaller than the last, and it stays at 50%; tanh and ReLU reach about 0.92. Learning rate sweep from 0.001 to 5.0 |

![Decision boundaries](day08_neural_nets/moons_boundary.png)

**Takeaways**

- Backprop is the chain rule applied layer by layer; check it with numerical gradients before trusting it.
- A network that can represent a function won't always find it; wider networks are easier to train.
- Sigmoid in hidden layers makes deep networks vanish; use ReLU or tanh.

## Day 9: PyTorch, autograd and the training loop

Folder: `day09_pytorch/`. Walkthrough and interview questions: [`EXPLAINED.md`](day09_pytorch/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| – | `common.py` | The Day 8 moons data and the 2-16-16-1 network as an `nn.Module` |
| 1 | `step1_autograd_vs_numpy.py` | autograd matches Day 8's hand-written backprop to about 1e-17 for tanh, ReLU and sigmoid |
| 2 | `step2_train_loop.py` | The five-line training loop. SGD and Adam both reach 0.940 on test; Adam gets below 0.2 training loss in 6–10 epochs, SGD in 32–60 |
| 3 | `step3_training_loop_bugs.py` | Bugs that raise no error: no `zero_grad()` drops test accuracy from 0.936 to 0.631; sigmoid twice costs 1.4 points; no `model.eval()` with dropout gives 0.885–0.935 on the same test set |
| 4 | `step4_digits_early_stopping.py` | A 10-class network on digits with early stopping and checkpointing: best validation loss at epoch 24, test 0.969 (logistic regression 0.964) |

![Early stopping](day09_pytorch/early_stopping.png)

**Takeaways**

- `loss.backward()` adds to `.grad`; call `optimizer.zero_grad()` every step.
- Output logits and let `BCEWithLogitsLoss` or `CrossEntropyLoss` apply the sigmoid or softmax.
- Call `model.eval()` and use `torch.no_grad()` whenever you evaluate or serve the model.

## Day 10: optimizers and learning rate schedules

Folder: `day10_optimizers/`. Walkthrough and interview questions: [`EXPLAINED.md`](day10_optimizers/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| – | `optimizers.py` | SGD, momentum, RMSProp and Adam from scratch in NumPy |
| 1 | `step1_ravine.py` | A valley 100x steeper one way: SGD needs 463 steps, momentum 139, Adam 104, RMSProp 7. Rotate the valley 45° and RMSProp needs 760, Adam 467, momentum still 145 |
| 2 | `step2_match_torch.py` | My optimizers match `torch.optim` to about 1e-16 over 200 steps |
| 3 | `step3_adam_bias_correction.py` | Without bias correction, Adam's early steps are up to 6.6x too large, not too small; at lr 0.01 that costs 1.2 points on digits |
| 4 | `step4_lr_schedules.py` | Constant, step, cosine and warmup+cosine all finish within 0.2 points on digits: the data is too easy for the schedule to matter |

![Optimizer paths](day10_optimizers/ravine_paths.png)

**Takeaways**

- Per-parameter step sizes (RMSProp, Adam) shine when hard directions line up with individual weights; momentum doesn't depend on that.
- Test an optimizer on a rotated problem before trusting a toy benchmark.
- Adam's bias correction stops early steps from being too large.

## Day 11: attention from scratch

Folder: `day11_attention/`. Walkthrough and interview questions: [`EXPLAINED.md`](day11_attention/EXPLAINED.md).

| Step | File | What it shows |
| --- | --- | --- |
| – | `attention.py` | Scaled dot-product attention, causal mask and multi-head attention in NumPy |
| 1 | `step1_attention_from_scratch.py` | Matches PyTorch's `scaled_dot_product_attention` and `nn.MultiheadAttention` to about 1e-16 |
| 2 | `step2_why_scale.py` | Without dividing by √d_k, at d_k = 1024 softmax puts 96% of the weight on one key and gradients are 7x smaller |
| 3 | `step3_position_blind.py` | Shuffling the input just shuffles attention's output. On a task that depends on order, no position information gives 0.504; learned position embeddings give 1.000 |
| 4 | `step4_key_value_recall.py` | Look up a key's value: 1 attention layer 0.328, 2 layers 1.000. The trained model puts 0.88 of its attention on the right value (takes about 5 minutes) |

![Why scale](day11_attention/why_scale.png)

**Takeaways**

- The √d_k keeps softmax from saturating as models get wider.
- Attention doesn't know order; position embeddings supply it.
- Some lookups need two hops, which one attention layer can't do.

## Run it

```bash
pip install -r requirements.txt
cd day01_overfitting
python step1_split.py
python step2_depth_sweep.py
python step3_noisy_overfit.py
cd ../day02_linear_regression
python step1_gradient_descent.py
python step2_learning_rate.py
python step3_sklearn_compare.py
cd ../day03_logistic_regression
python step1_logistic_gd.py
python step2_imbalance_threshold.py
cd ../day04_naive_bayes_knn
python step1_base_rate.py
python step2_naive_bayes.py
python step3_knn_scaling.py
python step4_roc_vs_pr.py
cd ../day05_trees_forests_boosting
python step1_compare_models.py
python step2_forest_from_scratch.py
python step3_importance_trap.py
cd ../day06_svm_clustering
python step1_kmeans_on_noise.py
python step2_kmeans_from_scratch.py
python step3_svm_kernels.py
python step4_kmeans_vs_dbscan.py
cd ../day07_project1_pipelines
python step1_leakage_on_noise.py
python step2_pca_from_scratch.py
python step3_pca_accuracy.py
python step4_model_shootout.py
cd ../day08_neural_nets
python step1_xor.py
python step2_gradient_check.py
python step3_train_moons.py
python step4_what_changes_training.py
cd ../day09_pytorch
python step1_autograd_vs_numpy.py
python step2_train_loop.py
python step3_training_loop_bugs.py
python step4_digits_early_stopping.py
cd ../day10_optimizers
python step1_ravine.py
python step2_match_torch.py
python step3_adam_bias_correction.py
python step4_lr_schedules.py
cd ../day11_attention
python step1_attention_from_scratch.py
python step2_why_scale.py
python step3_position_blind.py
python step4_key_value_recall.py
```
