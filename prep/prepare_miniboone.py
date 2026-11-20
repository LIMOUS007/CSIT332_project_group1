"""
prepare_miniboone.py
====================
CSIT332 Week 3 - Data Preparation Pipeline
Dataset : MiniBooNE Particle Identification  (OpenML ID 41150)
Author  : Sheikh Mohsin
Seed    : 42

Run
---
    python prep/prepare_miniboone.py

Outputs (written to data/, which is git-ignored)
-------------------------------------------------
    data/miniboone_clean.csv   - cleaned feature matrix (f1..fk) + target y
    data/miniboone_split.json  - frozen 70/30 stratified split indices
"""

# ---------------------------------------------------------------------------
# 0. Imports
# ---------------------------------------------------------------------------
import hashlib
import json
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------
NAME        = "miniboone"
OPENML_ID   = 41150
SEED        = 42
TEST_SIZE   = 0.30
SENTINEL    = -999.0        # placeholder for "no reading" in the raw file
EXPECTED_PREVALENCE = 0.2806        # register value, on all 130,064 shipped rows
EXPECTED_EMPTY_ROWS = 468           # rows that are SENTINEL in every feature
SAMPLE_SIZES = [50, 100, 200, 500, 1000, 2000]
MIN_POSITIVES = 5           # Component B skips a cell with fewer positives than this

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR  = REPO_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

OUT_CSV   = DATA_DIR / f"{NAME}_clean.csv"
OUT_SPLIT = DATA_DIR / f"{NAME}_split.json"

# ---------------------------------------------------------------------------
# 2. Download from OpenML
# ---------------------------------------------------------------------------
print("=" * 60)
print(f"[1/9] Downloading {NAME} (OpenML {OPENML_ID}) ...")
dataset = openml.datasets.get_dataset(
    OPENML_ID,
    download_data=True,
    download_qualities=False,
    download_features_meta_data=False,
)
X_raw, y_raw, _, _ = dataset.get_data(
    dataset_format="dataframe",
    target=dataset.default_target_attribute,
)
print(f"      Raw shape : {X_raw.shape}  |  target name : '{dataset.default_target_attribute}'")

# ---------------------------------------------------------------------------
# 3. Binarise target, drop empty rows
# ---------------------------------------------------------------------------
print("\n[2/9] Binarising target ...")
print(y_raw.value_counts(dropna=False).to_string())
y_all = (y_raw.astype(str).str.strip() == "True").astype(int).reset_index(drop=True)
print(f"      Shipped prevalence (all rows) : {y_all.mean():.4f}")
assert abs(y_all.mean() - EXPECTED_PREVALENCE) < 0.001, f"Unexpected prevalence {y_all.mean():.4f}"

# Some events are SENTINEL in all 50 features: there is no reading at all, so
# the row carries no information, and imputing it would create hundreds of
# identical fake events. These rows are removed BEFORE the split, so the split
# indices refer to the cleaned file and no row is dropped after the split.
X_all = X_raw.reset_index(drop=True).astype(float)
empty = (X_all == SENTINEL).all(axis=1)
print(f"      Rows with {SENTINEL:g} in every feature : {int(empty.sum())} "
      f"(class counts {y_all[empty].value_counts().to_dict()}) -> dropped before the split")
assert int(empty.sum()) == EXPECTED_EMPTY_ROWS
X = X_all[~empty].reset_index(drop=True)
y = y_all[~empty].reset_index(drop=True)
assert not (X == SENTINEL).any().any(), "partial sentinel rows remain; handle them as missing"

prevalence = y.mean()
print(f"      Positive class (electron neutrino) : {y.sum():,}  |  Prevalence : {prevalence:.4f}")

# Frozen 70/30 stratified split. It only needs y, so it comes first: every
# later step that learns from the data (constant columns, standardisation)
# uses pool rows only, so the frozen test rows never influence the cleaned
# values. No rows are dropped after this.
print(f"\n      Computing frozen 70/30 stratified split (seed={SEED}) ...")
pool_idx, test_idx = train_test_split(
    np.arange(len(y)), test_size=TEST_SIZE, random_state=SEED, stratify=y,
)
pool_prev = y.iloc[pool_idx].mean()
test_prev = y.iloc[test_idx].mean()
print(f"      Pool size : {len(pool_idx):,}  |  prevalence = {pool_prev:.4f}")
print(f"      Test size : {len(test_idx):,}  |  prevalence = {test_prev:.4f}")
assert abs(pool_prev - prevalence) < 0.005 and abs(test_prev - prevalence) < 0.005

# ---------------------------------------------------------------------------
# 4-6. Identifier columns, missing values, categoricals
# ---------------------------------------------------------------------------
print("\n[3/9] Identifier / duplicate columns: none (50 particle-ID measurements).")
print("[4/9] Missing values: none after the empty rows are removed.")
assert X.isna().sum().sum() == 0
print("[5/9] Encoding categorical features: none (all columns numeric).")

# ---------------------------------------------------------------------------
# 7. Drop zero-variance columns
# ---------------------------------------------------------------------------
print("\n[6/9] Removing zero-variance columns ...")
stds = X.iloc[pool_idx].std(ddof=0)
const_cols = stds[stds == 0].index.tolist()
print(f"      Dropping columns constant in the pool: {const_cols or 'none'}")
X = X.drop(columns=const_cols)

# ---------------------------------------------------------------------------
# 8. Standardise (population std) and rename columns f1..fk
# ---------------------------------------------------------------------------
print("\n[7/9] Standardising with pool mean / std and renaming columns ...")
pool_X = X.iloc[pool_idx]
X = (X - pool_X.mean()) / pool_X.std(ddof=0)
k = X.shape[1]
X.columns = [f"f{i}" for i in range(1, k + 1)]
print(f"      Feature count k = {k}  ->  columns f1 ... f{k}")

# ---------------------------------------------------------------------------
# 9. Sanity checks
# ---------------------------------------------------------------------------
print("\n[8/9] Running sanity checks ...")
assert X.isna().sum().sum() == 0, "NaN values remain"
assert set(y.unique()) == {0, 1}, f"Unexpected y values: {y.unique()}"
assert all(X.dtypes == np.float64), "Non-float columns remain"
assert np.isfinite(X.to_numpy()).all(), "Non-finite values remain"
assert X.iloc[pool_idx].mean().abs().max() < 1e-6, "Pool mean not ~0"
assert (X.iloc[pool_idx].std(ddof=0) - 1).abs().max() < 1e-6, "Pool std not ~1"
print("      OK  no NaN | y in {0,1} | all float64 | pool mean 0, std 1")

df_out = X.copy()
df_out["y"] = y.values
df_out.to_csv(OUT_CSV, index=False)
csv_md5 = hashlib.md5(OUT_CSV.read_bytes()).hexdigest()
print(f"      Saved : {OUT_CSV}  {df_out.shape}  MD5 {csv_md5}")

# Smallest sample size Component B can run: positives = round(n * prevalence) >= 5
feasible = [n for n in SAMPLE_SIZES if round(n * prevalence) >= MIN_POSITIVES]
min_n = feasible[0] if feasible else None
print(f"      Smallest feasible n_sub (>= {MIN_POSITIVES} positives) : {min_n}")

# ---------------------------------------------------------------------------
# 10. Save the frozen split (computed in step 3)
# ---------------------------------------------------------------------------
print("\n[9/9] Saving frozen 70/30 split ...")
split_record = {
    "dataset"   : NAME,
    "openml_id" : OPENML_ID,
    "seed"      : SEED,
    "test_size" : TEST_SIZE,
    "n_shipped" : int(len(y_all)),
    "n_dropped_empty_rows": int(empty.sum()),
    "n_total"   : int(len(y)),
    "n_pool"    : int(len(pool_idx)),
    "n_test"    : int(len(test_idx)),
    "prevalence": float(round(prevalence, 6)),
    "pool_prev" : float(round(pool_prev, 6)),
    "test_prev" : float(round(test_prev, 6)),
    "min_feasible_n_sub": min_n,
    "csv_md5"   : csv_md5,
    "pool_idx"  : sorted(pool_idx.tolist()),
    "test_idx"  : sorted(test_idx.tolist()),
}
with open(OUT_SPLIT, "w") as fh:
    json.dump(split_record, fh, indent=2)
print(f"      Saved : {OUT_SPLIT}")

print("\n" + "=" * 60)
print(f"PROFILE | {NAME} | rows {len(y):,} | features {k} | "
      f"prevalence {prevalence:.4f} | seed {SEED} | min n_sub {min_n}")
print("=" * 60)
