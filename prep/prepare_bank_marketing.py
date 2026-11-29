import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import json
import hashlib
from pathlib import Path

# Write to <repo>/data no matter which directory the script is run from
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NAME = "bank_marketing"
OPENML_ID = 1461
SEED = 332
TEST_SIZE = 0.30
SAMPLE_SIZES = [50, 100, 200, 500, 1000, 2000]
MIN_POSITIVES = 5  # Component B skips a cell with fewer positives than this

print(f"Fetching {NAME} (OpenML ID {OPENML_ID})...")
bunch = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto")
df = bunch.frame

# 1. Target encoding ('yes' / '2' -> 1 [positive class: subscribed], others -> 0)
target_col = bunch.target_names[0] if bunch.target_names else df.columns[-1]
df['y'] = df[target_col].astype(str).str.lower().str.strip().isin(['yes', '2']).astype(int)
if target_col != 'y':
    df = df.drop(columns=[target_col])

# Frozen stratified 70/30 split. It only needs y, so it comes first: every later
# step that learns from the data (missing-column cap, imputation, zero-variance
# columns, standardisation) uses pool rows only, so the frozen test rows never
# influence the cleaned values. No rows are dropped after this.
indices = np.arange(len(df))
train_idx, test_idx = train_test_split(indices, test_size=TEST_SIZE, random_state=SEED, stratify=df['y'].values)

# Drop V12 (duration): call length is only known after the call ends, so it leaks the outcome
df = df.drop(columns=['V12'])

# 2. Sentinels & Missing Values
# V16 (poutcome) 'unknown' means "not in a previous campaign", a real level, so keep it
poutcome = df['V16']
df = df.replace(['?', 'unknown', 'UNKNOWN'], np.nan)
df['V16'] = poutcome

# V9 (contact) unknowns cluster in the early calls, so keep them as their own category
df['V9'] = df['V9'].astype(object).fillna('Missing')

# Drop columns >30% missing in the pool
missing_pct = df.iloc[train_idx].isnull().mean()
cols_to_drop = missing_pct[missing_pct > 0.30].index.tolist()
if cols_to_drop:
    df = df.drop(columns=cols_to_drop)

# Impute remaining missing values with pool median / mode
for col in df.columns:
    if col == 'y':
        continue
    if df[col].isnull().sum() > 0:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].iloc[train_idx].median())
        else:
            df[col] = df[col].fillna(df[col].iloc[train_idx].mode()[0])

# 3. Categorical encoding
cat_cols = [c for c in df.select_dtypes(include=['object', 'category']).columns if c != 'y']
if cat_cols:
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# 4. Standardise & rename columns
X = df.drop(columns=['y']).astype(float)
y = df['y'].values

# Remove columns with zero variance in the pool
variances = X.iloc[train_idx].var(ddof=0)
zero_var = variances[variances == 0].index
if len(zero_var) > 0:
    X = X.drop(columns=zero_var)

# Standardise with pool mean / std
X_pool = X.iloc[train_idx]
X_scaled = (X - X_pool.mean(axis=0)) / X_pool.std(axis=0, ddof=0)
X_scaled.columns = [f"f{i+1}" for i in range(X_scaled.shape[1])]

assert np.isfinite(X_scaled.to_numpy()).all(), "Non-finite values remain"
assert X_scaled.iloc[train_idx].mean().abs().max() < 1e-6, "Pool mean not ~0"
assert (X_scaled.iloc[train_idx].std(ddof=0) - 1).abs().max() < 1e-6, "Pool std not ~1"

clean_df = X_scaled.copy()
clean_df['y'] = y

# Save Clean CSV
DATA_DIR.mkdir(exist_ok=True)
csv_path = DATA_DIR / f"{NAME}_clean.csv"
clean_df.to_csv(csv_path, index=False)

# 5. Save the stratified 70/30 split (computed right after target encoding)
csv_md5 = hashlib.md5(csv_path.read_bytes()).hexdigest()
prevalence = float(y.mean())
pool_prev = float(y[train_idx].mean())
test_prev = float(y[test_idx].mean())
assert abs(pool_prev - prevalence) < 0.005 and abs(test_prev - prevalence) < 0.005

# Smallest sample size Component B can run: positives = round(n * prevalence) >= 5
feasible = [n for n in SAMPLE_SIZES if round(n * prevalence) >= MIN_POSITIVES]
min_n = feasible[0] if feasible else None

# Same split-file fields as every other dataset in manifest.csv
split_data = {
    "dataset"   : NAME,
    "openml_id" : OPENML_ID,
    "seed"      : SEED,
    "test_size" : TEST_SIZE,
    "n_total"   : int(len(y)),
    "n_pool"    : int(len(train_idx)),
    "n_test"    : int(len(test_idx)),
    "prevalence": float(round(prevalence, 6)),
    "pool_prev" : float(round(pool_prev, 6)),
    "test_prev" : float(round(test_prev, 6)),
    "min_feasible_n_sub": min_n,
    "csv_md5"   : csv_md5,
    "pool_idx"  : sorted(train_idx.tolist()),
    "test_idx"  : sorted(test_idx.tolist()),
}

with open(DATA_DIR / f"{NAME}_split.json", "w") as f:
    json.dump(split_data, f, indent=2)

print("=" * 60)
print(f"SUCCESS: {NAME} processed.")
print(f"Rows: {len(clean_df)}, Features: {X_scaled.shape[1]}, Prevalence: {y.mean():.4f}")
print("All sanity checks passed!")
print("=" * 60)