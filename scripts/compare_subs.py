"""Compare two submission files side by side."""

import numpy as np
import pandas as pd

A_PATH = "submissions/submission_20260502_114223.csv"
B_PATH = "submissions/submission_20260502_114701.csv"
A_LABEL = "114223 (no bias corr)"
B_LABEL = "114701 (station bias)"

a = pd.read_csv(A_PATH)
b = pd.read_csv(B_PATH)

va = a["TargetMBE"]
vb = b["TargetMBE"]
diff = vb - va

print("=== SUMMARY STATS ===")
fmt = "{:30s} {:>12s} {:>12s} {:>12s}"
print(fmt.format("", A_LABEL, B_LABEL, "delta"))
print("-" * 68)
rows = [
    ("min",       va.min(),        vb.min(),       diff.min()),
    ("mean",      va.mean(),       vb.mean(),       diff.mean()),
    ("max",       va.max(),        vb.max(),       diff.max()),
    ("std",       va.std(),        vb.std(),        diff.std()),
]
for label, av, bv, dv in rows:
    print("{:30s} {:>12.3f} {:>12.3f} {:>+12.3f}".format(label, av, bv, dv))

neg_a, neg_b = (va < 0).sum(), (vb < 0).sum()
print("{:30s} {:>12,} {:>12,} {:>+12,}".format("negatives", neg_a, neg_b, neg_b - neg_a))
above_a, above_b = (va > 1500).sum(), (vb > 1500).sum()
print("{:30s} {:>12,} {:>12,}".format("above 1500 W/m2", above_a, above_b))

print()
print("=== DIFFERENCE DISTRIBUTION ===")
print(f"Identical rows (|diff| < 0.001): {(diff.abs() < 0.001).sum():,}")
print(f"Mean abs difference:             {diff.abs().mean():.4f}")
print(f"Max abs difference:              {diff.abs().max():.4f}")
print(f"Rows shifted > 5 W/m2:          {(diff.abs() > 5).sum():,}")
print(f"Rows shifted > 20 W/m2:         {(diff.abs() > 20).sum():,}")

print()
print("=== WHAT CHANGED ===")
# Identify which direction the bias went
went_up   = (diff > 0.001).sum()
went_down = (diff < -0.001).sum()
unchanged = (diff.abs() <= 0.001).sum()
print(f"Predictions went UP   in 114701: {went_up:,}")
print(f"Predictions went DOWN in 114701: {went_down:,}")
print(f"Unchanged:                       {unchanged:,}")
print()
print("Implication:")
print(f"  OOF station biases were mostly POSITIVE (model over-predicted)")
if diff.mean() > 0:
    print(f"  Net shift is +{diff.mean():.3f} W/m2 — bias correction pushed predictions UP overall.")
else:
    print(f"  Net shift is {diff.mean():.3f} W/m2 — bias correction pushed predictions DOWN overall.")
