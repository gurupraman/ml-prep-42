"""Day 4, step 1: the base-rate problem, worked out with Bayes' theorem and checked by simulation.

A fraud detector catches 95% of fraud and wrongly flags 5% of normal transactions.
Only 5% of transactions are fraud. If it flags yours, how likely is it to really be fraud?
"""
import numpy as np

prior = 0.05          # P(fraud): the base rate
sensitivity = 0.95    # P(flag | fraud)
false_pos = 0.05      # P(flag | not fraud)

# Bayes' theorem: P(fraud | flag) = P(flag | fraud) * P(fraud) / P(flag)
p_flag = sensitivity * prior + false_pos * (1 - prior)
posterior = sensitivity * prior / p_flag
print(f"P(flag)          = {p_flag:.4f}")
print(f"P(fraud | flag)  = {posterior:.3f}")

# The same thing with counts, out of 1,000 transactions
n = 1000
fraud = n * prior
caught = fraud * sensitivity
false_alarms = (n - fraud) * false_pos
print(f"\nOut of {n}: {fraud:.0f} fraud, {caught:.1f} caught, {false_alarms:.1f} false alarms")
print(f"share of flags that are real fraud: {caught / (caught + false_alarms):.3f}")

# Check by simulation
rng = np.random.default_rng(42)
N = 1_000_000
is_fraud = rng.random(N) < prior
flagged = np.where(is_fraud, rng.random(N) < sensitivity, rng.random(N) < false_pos)
print(f"\nsimulated P(fraud | flag) over {N:,} transactions: {is_fraud[flagged].mean():.3f}")

# How the answer moves with the base rate
print("\nbase rate -> P(fraud | flag)")
for base in [0.5, 0.2, 0.05, 0.01, 0.001]:
    p = sensitivity * base / (sensitivity * base + false_pos * (1 - base))
    print(f"  {base:>6.1%}  ->  {p:.1%}")
