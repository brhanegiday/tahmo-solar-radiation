"""Sanity-check a new submission against SampleSubmission and a previous sub."""

import pandas as pd

sample = pd.read_csv("data/SampleSubmission.csv")
new_sub = pd.read_csv("submissions/submission_20260502_014917.csv")
prev_sub = pd.read_csv("submissions/submission_20260502_004806.csv")

print("=== ROW COUNT CHECK ===")
print(f"SampleSubmission: {len(sample):,}")
print(f"New submission:   {len(new_sub):,}")
print(f"Previous sub:     {len(prev_sub):,}")
print(f"Row count match:  {len(new_sub) == len(sample)}")

print("\n=== NaN CHECK ===")
print(f"NaNs in TargetMBE:  {new_sub['TargetMBE'].isna().sum()}")
print(f"NaNs in TargetRMSE: {new_sub['TargetRMSE'].isna().sum()}")

print("\n=== VALUE CHECKS ===")
vals = new_sub["TargetMBE"]
print(f"Negatives:     {(vals < 0).sum()}")
print(f"Above 1500:    {(vals > 1500).sum()}")
print(f"MBE == RMSE:   {(new_sub['TargetMBE'] == new_sub['TargetRMSE']).all()}")

print("\n=== NEW SUBMISSION STATS ===")
print(f"Min:       {vals.min():.4f}")
print(f"Mean:      {vals.mean():.4f}")
print(f"Max:       {vals.max():.4f}")
print(f"Std:       {vals.std():.4f}")
print(f"% nonzero: {(vals > 0).mean() * 100:.1f}%")

prev_vals = prev_sub["TargetMBE"]
print("\n=== PREVIOUS SUBMISSION STATS ===")
print(f"Min:       {prev_vals.min():.4f}")
print(f"Mean:      {prev_vals.mean():.4f}")
print(f"Max:       {prev_vals.max():.4f}")
print(f"Std:       {prev_vals.std():.4f}")
print(f"% nonzero: {(prev_vals > 0).mean() * 100:.1f}%")

print("\n=== DELTA (new - prev) ===")
print(f"Mean shift: {vals.mean() - prev_vals.mean():+.4f}")
print(f"Max shift:  {vals.max() - prev_vals.max():+.4f}")
