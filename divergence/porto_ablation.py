"""
porto_ablation.py
=================
Which preparation decision makes logistic regression and gradient boosting swap
order on Porto Seguro between the two groups' versions?

Starts from Group 1's decisions (OpenML 42742, Group 1's frozen split) and
switches Group 7's decisions on one at a time:

  calc     drop the 20 ps_calc_* columns (they are absent from OpenML 42206,
           Group 7's source)
  level    a missing categorical value becomes its own level instead of the
           pool mode
  car11    drop ps_car_11_cat (104 levels) instead of keeping its pool top 20

Each variant is scored exactly as run_auc.py does (Component B's models, a
stratified 20,000-row pool sample, Component B's 10,000 test rows), repeated
over the ten pool seeds of seed_check.py. Features are not pre-standardised:
both pipelines start with a StandardScaler, which makes that step irrelevant.

Run (from the repository root; needs the openml package and network or cache)
---------------------------------------------------------------------------
    python divergence/porto_ablation.py

Writes divergence/porto_ablation.csv.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import run_auc  # noqa: E402  (sets the thread environment variables before numpy)

import json  # noqa: E402

import numpy as np  # noqa: E402
import openml  # noqa: E402
import pandas as pd  # noqa: E402

OPENML_ID = 42742
MISSING_CAP = 0.30
HIGH_CARD = 50
TOP_N = 20
SEEDS = list(range(1, 11))

VARIANTS = [
    ("G1 decisions", dict(calc=False, level=False, car11=False)),
    ("+ drop ps_calc_*", dict(calc=True, level=False, car11=False)),
    ("+ missing as level", dict(calc=False, level=True, car11=False)),
    ("+ drop ps_car_11_cat", dict(calc=False, level=False, car11=True)),
    ("all three (G7 decisions)", dict(calc=True, level=True, car11=True)),
]


def build(X_raw: pd.DataFrame, pool_idx: np.ndarray, calc: bool, level: bool, car11: bool) -> np.ndarray:
    """Group 1's prepare_porto_seguro.py steps 5-7, with Group 7's choices switchable."""
    X = X_raw.copy()
    if calc:
        X = X.drop(columns=[c for c in X.columns if c.startswith("ps_calc_")])
    miss = X.iloc[pool_idx].isna().mean()
    X = X.drop(columns=miss[miss > MISSING_CAP].index.tolist())
    if car11:
        X = X.drop(columns=["ps_car_11_cat"])

    cat_cols = [c for c in X.columns if c.endswith(("_cat", "_bin"))]
    num_cols = [c for c in X.columns if c not in cat_cols]
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="raise").astype(float)
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].iloc[pool_idx].median())
    for c in cat_cols:
        X[c] = X[c].astype(str).where(X[c].notna(), np.nan)
        if X[c].isna().any():
            X[c] = X[c].fillna("missing" if level else X[c].iloc[pool_idx].mode()[0])
        if X[c].nunique() > HIGH_CARD:
            top = X[c].iloc[pool_idx].value_counts().index[:TOP_N]
            X[c] = X[c].where(X[c].isin(top), "Other")
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float).astype(float)
    sd = X.iloc[pool_idx].std(ddof=0)
    X = X.drop(columns=sd[sd == 0].index.tolist())
    return X.to_numpy(dtype=np.float64)


def main():
    ds = openml.datasets.get_dataset(OPENML_ID, download_data=True, download_qualities=False,
                                     download_features_meta_data=False)
    X_raw, y_raw, _, _ = ds.get_data(dataset_format="dataframe", target=ds.default_target_attribute)
    X_raw = X_raw.reset_index(drop=True)
    for c in X_raw.select_dtypes(include="category").columns:
        X_raw[c] = X_raw[c].astype(object)
    y = (y_raw.astype(str).reset_index(drop=True) == "1").astype(int).to_numpy()

    split = json.loads((ROOT / "data" / "porto_seguro_split.json").read_text())
    pool_idx = np.sort(np.asarray(split["pool_idx"], dtype=int))
    test_idx = np.sort(np.asarray(split["test_idx"], dtype=int))
    assert len(pool_idx) + len(test_idx) == len(y)
    test_used, _ = run_auc.cap_stratified(test_idx, y, run_auc.TEST_CAP_SIZE, run_auc.TEST_CAP_SEED)

    rows = []
    for name, opts in VARIANTS:
        X = build(X_raw, pool_idx, **opts)
        for seed in SEEDS:
            pool_used, _ = run_auc.cap_stratified(pool_idx, y, run_auc.POOL_CAP_SIZE, seed)
            aucs = {}
            for clf_id, pipe in run_auc.make_classifiers().items():
                pipe.fit(X[pool_used], y[pool_used])
                aucs[clf_id] = run_auc.score_auc(pipe, X[test_used], y[test_used])
            rows.append({"variant": name, **opts, "features": X.shape[1], "seed_pool": seed,
                         "auc_logreg": round(aucs["logreg"], 6), "auc_gb": round(aucs["gb"], 6)})
        print(f"{name}: {X.shape[1]} features", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "porto_ablation.csv", index=False, lineterminator="\n")
    summary = (df.assign(gb_wins=df["auc_gb"] > df["auc_logreg"])
                 .groupby("variant", sort=False)
                 .agg(features=("features", "first"),
                      logreg_mean=("auc_logreg", "mean"), logreg_sd=("auc_logreg", "std"),
                      gb_mean=("auc_gb", "mean"), gb_sd=("auc_gb", "std"),
                      gb_wins=("gb_wins", "sum"))
                 .round(4))
    print(summary.to_string())


if __name__ == "__main__":
    main()
