"""Day 4, step 2: Gaussian Naive Bayes from scratch, checked against scikit-learn.

Naive Bayes applies Bayes' theorem to every class and picks the most likely one.
"Naive" = it assumes features are independent given the class, so the likelihood
is a product of one-dimensional Gaussians.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


class MyGaussianNB:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.priors = np.array([np.mean(y == c) for c in self.classes])
        self.means = np.array([X[y == c].mean(axis=0) for c in self.classes])
        # small variance floor so a constant feature can't divide by zero (sklearn does the same)
        eps = 1e-9 * X.var(axis=0).max()
        self.vars = np.array([X[y == c].var(axis=0) for c in self.classes]) + eps
        return self

    def log_posterior(self, X):
        # log P(c) + sum over features of log N(x | mean_c, var_c); work in logs to avoid underflow
        out = []
        for prior, mu, var in zip(self.priors, self.means, self.vars):
            log_lik = -0.5 * np.sum(np.log(2 * np.pi * var) + (X - mu) ** 2 / var, axis=1)
            out.append(np.log(prior) + log_lik)
        return np.column_stack(out)

    def predict(self, X):
        return self.classes[np.argmax(self.log_posterior(X), axis=1)]


mine = MyGaussianNB().fit(X_train, y_train)
sk = GaussianNB().fit(X_train, y_train)

pred_mine, pred_sk = mine.predict(X_test), sk.predict(X_test)
print(f"features: {X.shape[1]}, train rows: {len(y_train)}, test rows: {len(y_test)}")
print(f"test accuracy  mine {np.mean(pred_mine == y_test):.3f}   sklearn {np.mean(pred_sk == y_test):.3f}")
print(f"predictions identical on {np.mean(pred_mine == pred_sk):.1%} of test rows")
