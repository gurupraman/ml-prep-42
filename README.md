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

## Run it

```bash
pip install -r requirements.txt
cd day01_overfitting
python step1_split.py
python step2_depth_sweep.py
python step3_noisy_overfit.py
```
