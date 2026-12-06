"""
seed_check.py
=============
How much of an AUC difference between two versions is just the random 20,000-row
pool sample? For each version, repeat run_auc.py's fit with ten different pool
seeds (the frozen test rows stay fixed, Component B's 10,000) and report the mean
and standard deviation of each classifier's AUC, and how often gradient boosting
beats logistic regression.

Run (from the repository root)
------------------------------
    python divergence/seed_check.py --manifest manifest.csv --version G1
    python divergence/seed_check.py --manifest <G7 repo>/manifest.csv --version G7 \
        --data-pattern "out/prepared/{id}.csv"

Writes divergence/divergence_auc_seeds.csv (one row per version and seed; rows of
the same version are replaced on rerun) and prints the summary.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_auc  # noqa: E402  (sets the thread environment variables before numpy)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEEDS = list(range(1, 11))


def seeds_for_version(dataset_id, version, data_csv, split_file):
    df = pd.read_csv(data_csv)
    X = df.drop(columns="y").to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=int)
    del df
    pool_idx, test_idx = run_auc.load_split(split_file, len(y))
    test_used, _ = run_auc.cap_stratified(test_idx, y, run_auc.TEST_CAP_SIZE, run_auc.TEST_CAP_SEED)
    rows = []
    for seed in SEEDS:
        pool_used, _ = run_auc.cap_stratified(pool_idx, y, run_auc.POOL_CAP_SIZE, seed)
        aucs = {}
        for clf_id, pipe in run_auc.make_classifiers().items():
            pipe.fit(X[pool_used], y[pool_used])
            aucs[clf_id] = run_auc.score_auc(pipe, X[test_used], y[test_used])
        rows.append({"dataset_id": dataset_id, "version": version, "seed_pool": seed,
                     "auc_logreg": round(aucs["logreg"], 6), "auc_gb": round(aucs["gb"], 6)})
    print(f"[{version}] {dataset_id}: done", flush=True)
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.assign(gb_wins=df["auc_gb"] > df["auc_logreg"]).groupby(["dataset_id", "version"], sort=False)
    out = g.agg(logreg_mean=("auc_logreg", "mean"), logreg_sd=("auc_logreg", "std"),
                gb_mean=("auc_gb", "mean"), gb_sd=("auc_gb", "std"),
                gb_wins=("gb_wins", "sum"), n=("gb_wins", "size")).round(4)
    return out.reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--version", choices=["G1", "G7"], required=True)
    p.add_argument("--data-pattern", default="data/{id}_clean.csv")
    p.add_argument("--datasets", nargs="*", default=run_auc.SHARED_DATASETS)
    p.add_argument("--out", type=Path, default=HERE / "divergence_auc_seeds.csv")
    args = p.parse_args()

    root = args.manifest.resolve().parent
    man = pd.read_csv(args.manifest, dtype=str).set_index("dataset_id")
    rows = []
    for d in args.datasets:
        rows += seeds_for_version(d, args.version, root / args.data_pattern.format(id=d),
                                  root / man.loc[d, "split_file"])
    new = pd.DataFrame(rows)
    if args.out.exists():
        old = pd.read_csv(args.out)
        old = old[~((old["version"] == args.version) & old["dataset_id"].isin(args.datasets))]
        new = pd.concat([old, new], ignore_index=True)
    order = {d: i for i, d in enumerate(run_auc.SHARED_DATASETS)}
    new = new.sort_values(["dataset_id", "version", "seed_pool"],
                          key=lambda s: s.map(order) if s.name == "dataset_id" else s)
    new.to_csv(args.out, index=False, lineterminator="\n")
    print(f"Wrote {args.out} ({len(new)} rows)")
    print(summarise(new).to_string(index=False))


if __name__ == "__main__":
    main()
