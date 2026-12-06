"""
run_auc.py
==========
CSIT332 Step 4, Component A, Task 2: does independent preparation change the AUC?

For each dataset version: take the study pool from that version's own split
file (a stratified 20,000 rows if it is larger), fit logistic regression and
gradient boosting with exactly Component B's settings, and score AUC on that
version's frozen test set (capped at a stratified 10,000 rows).

Model settings, split loading, the test cap and AUC scoring copy Component B's
build_results.py (rk4500/CSIT332-Component-B), so a version's numbers are
the ones Component B's pipeline would see.

The same script runs on both groups' repositories: it reads either manifest
and either split format (.json with pool_idx/test_idx, or .csv with
row_index/split).

Run (from the repository root)
------------------------------
    # Group 1: clean CSVs in data/<id>_clean.csv
    python divergence/run_auc.py --manifest manifest.csv --version G1

    # Group 7: clean CSVs in out/prepared/<id>.csv
    python divergence/run_auc.py --manifest manifest.csv --version G7 \
        --data-pattern "out/prepared/{id}.csv"

    # Once both groups' rows are in one file: add the comparison columns
    python divergence/run_auc.py --compare divergence/divergence_auc.csv
"""
import os

# Same as Component B: single-threaded BLAS for byte-identical reruns.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_var] = "1"

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SHARED_DATASETS = [
    "adult",
    "bank_marketing",
    "porto_seguro",
    "aps_failure",
    "miniboone",
    "nomao",
    "higgs",
]
POOL_CAP_SIZE = 20_000
POOL_CAP_SEED = 42
TEST_CAP_SIZE = 10_000  # Component B's TEST_CAP_SIZE
TEST_CAP_SEED = 332     # Component B's TEST_CAP_SEED: same test rows as B uses

OUT_COLUMNS = [
    "dataset_id", "version", "source", "final_rows", "final_features",
    "pool_rows", "pool_used", "test_rows", "test_used", "prevalence",
    "auc_logreg", "auc_gb", "better", "csv_md5", "md5_match",
    "seed_pool", "seed_test", "sklearn_version", "fit_seconds",
]


def make_classifiers() -> dict[str, Pipeline]:
    """Component B's logreg and gb pipelines, unchanged."""
    return {
        "logreg": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=0))]
        ),
        "gb": Pipeline(
            [("scaler", StandardScaler()), ("clf", HistGradientBoostingClassifier(max_iter=100, random_state=0))]
        ),
    }


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score_auc(pipe: Pipeline, X: np.ndarray, y: np.ndarray) -> float:
    """Component B's scoring for non-SVM classifiers: predict_proba of class 1."""
    classes = list(pipe.classes_)
    scores = pipe.predict_proba(X)[:, classes.index(1)]
    return float(roc_auc_score(y, scores))


def load_split(split_path: Path, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Component B's load_split: read .json or .csv and validate coverage."""
    if split_path.suffix.lower() == ".json":
        with split_path.open("r") as fh:
            data = json.load(fh)
        pool_idx = np.sort(np.asarray(data["pool_idx"], dtype=int))
        test_idx = np.sort(np.asarray(data["test_idx"], dtype=int))
    elif split_path.suffix.lower() == ".csv":
        sdf = pd.read_csv(split_path)
        pool_idx = np.sort(sdf.loc[sdf["split"] == "pool", "row_index"].to_numpy(dtype=int))
        test_idx = np.sort(sdf.loc[sdf["split"] == "test", "row_index"].to_numpy(dtype=int))
    else:
        raise ValueError(f"Unsupported split file format: {split_path}")

    if len(pool_idx) + len(test_idx) != n_rows:
        raise ValueError(f"Split size mismatch: pool({len(pool_idx)}) + test({len(test_idx)}) != {n_rows}")
    if len(np.intersect1d(pool_idx, test_idx)) != 0:
        raise ValueError("Split pool_idx and test_idx overlap")
    if not np.array_equal(np.sort(np.concatenate([pool_idx, test_idx])), np.arange(n_rows)):
        raise ValueError("Split indices do not exactly cover 0..n_rows-1")
    return pool_idx, test_idx


def cap_stratified(idx: np.ndarray, y: np.ndarray, size: int, seed: int) -> tuple[np.ndarray, int | None]:
    """Stratified random subset of idx of the given size, or idx itself if smaller."""
    if len(idx) <= size:
        return idx, None
    kept, _ = train_test_split(idx, train_size=size, stratify=y[idx], random_state=seed)
    return np.sort(kept), seed


def run_one(dataset_id: str, version: str, source: str, data_csv: Path, split_file: Path,
            expected_md5: str | None, allow_md5_mismatch: bool = False) -> dict:
    print(f"[{version}] {dataset_id}: reading {data_csv}", flush=True)
    actual_md5 = compute_md5(data_csv)
    md5_match = None if expected_md5 is None else actual_md5 == expected_md5
    if md5_match is False and allow_md5_mismatch:
        print(f"[{version}] {dataset_id}: WARNING MD5 {actual_md5} != manifest {expected_md5}; "
              "continuing (--allow-md5-mismatch), recorded as md5_match=False", flush=True)
    elif md5_match is False:
        raise SystemExit(
            f"{dataset_id}: MD5 mismatch for {data_csv} (expected {expected_md5}, got {actual_md5}). "
            "Regenerate the clean CSV with the preparing group's pinned requirements."
        )

    df = pd.read_csv(data_csv)
    if "y" not in df.columns:
        raise ValueError(f"Target column 'y' missing from {data_csv}")
    feature_cols = [c for c in df.columns if c != "y"]
    if df.isna().any().any():
        raise ValueError(f"{data_csv} contains missing values")
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=int)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"Target y must be binary 0/1, found {np.unique(y)}")
    del df

    pool_idx, test_idx = load_split(split_file, len(y))
    pool_used, seed_pool = cap_stratified(pool_idx, y, POOL_CAP_SIZE, POOL_CAP_SEED)
    test_used, seed_test = cap_stratified(test_idx, y, TEST_CAP_SIZE, TEST_CAP_SEED)

    t0 = time.perf_counter()
    aucs = {}
    for clf_id, pipe in make_classifiers().items():
        pipe.fit(X[pool_used], y[pool_used])
        aucs[clf_id] = score_auc(pipe, X[test_used], y[test_used])
    fit_seconds = time.perf_counter() - t0

    better = "logreg" if aucs["logreg"] > aucs["gb"] else ("gb" if aucs["gb"] > aucs["logreg"] else "tie")
    print(f"[{version}] {dataset_id}: logreg={aucs['logreg']:.4f} gb={aucs['gb']:.4f} -> {better}"
          f" ({fit_seconds:.1f}s)", flush=True)
    return {
        "dataset_id": dataset_id,
        "version": version,
        "source": source,
        "final_rows": len(y),
        "final_features": len(feature_cols),
        "pool_rows": len(pool_idx),
        "pool_used": len(pool_used),
        "test_rows": len(test_idx),
        "test_used": len(test_used),
        "prevalence": round(float(y.mean()), 4),
        "auc_logreg": round(aucs["logreg"], 6),
        "auc_gb": round(aucs["gb"], 6),
        "better": better,
        "csv_md5": actual_md5,
        "md5_match": "" if md5_match is None else md5_match,
        "seed_pool": "" if seed_pool is None else seed_pool,
        "seed_test": "" if seed_test is None else seed_test,
        "sklearn_version": sklearn.__version__,
        "fit_seconds": round(fit_seconds, 1),
    }


def write_rows(rows: list[dict], out: Path) -> None:
    """Write rows, replacing any existing rows of the same (dataset_id, version)."""
    new = pd.DataFrame(rows, columns=OUT_COLUMNS)
    if out.exists():
        old = pd.read_csv(out, dtype=str, keep_default_na=False)
        keys = set(zip(new["dataset_id"], new["version"]))
        old = old[[k not in keys for k in zip(old["dataset_id"], old["version"])]]
        new = pd.concat([old[[c for c in OUT_COLUMNS if c in old.columns]], new.astype(str)], ignore_index=True)
    order = {d: i for i, d in enumerate(SHARED_DATASETS)}
    new = new.sort_values(by=["dataset_id", "version"], key=lambda s: s.map(order) if s.name == "dataset_id" else s)
    out.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(out, index=False, lineterminator="\n")
    print(f"Wrote {out} ({len(new)} rows)")


def compare(path: Path) -> None:
    """Per dataset: AUC differences between the two versions and whether the order agrees."""
    df = pd.read_csv(path)
    out_rows = []
    for dataset_id, g in df.groupby("dataset_id", sort=False):
        if set(g["version"]) != {"G1", "G7"}:
            print(f"{dataset_id}: needs both G1 and G7 rows, found {sorted(g['version'])}; skipped")
            continue
        g1 = g[g["version"] == "G1"].iloc[0]
        g7 = g[g["version"] == "G7"].iloc[0]
        out_rows.append({
            "dataset_id": dataset_id,
            "auc_logreg_G1": g1["auc_logreg"], "auc_logreg_G7": g7["auc_logreg"],
            "diff_logreg": round(g1["auc_logreg"] - g7["auc_logreg"], 6),
            "auc_gb_G1": g1["auc_gb"], "auc_gb_G7": g7["auc_gb"],
            "diff_gb": round(g1["auc_gb"] - g7["auc_gb"], 6),
            "better_G1": g1["better"], "better_G7": g7["better"],
            "same_order": g1["better"] == g7["better"],
        })
    out = path.with_name("divergence_auc_comparison.csv")
    pd.DataFrame(out_rows).to_csv(out, index=False, lineterminator="\n")
    print(f"Wrote {out} ({len(out_rows)} datasets)")


def main() -> None:
    p = argparse.ArgumentParser(description="Component A Step 4 Task 2: AUC on each dataset version")
    p.add_argument("--manifest", type=Path, help="A group's manifest.csv; runs every shared dataset in it")
    p.add_argument("--version", choices=["G1", "G7"], help="Which group's version this is")
    p.add_argument("--data-pattern", default="data/{id}_clean.csv",
                   help="Clean CSV path relative to the manifest's folder; {id} is the dataset_id")
    p.add_argument("--datasets", nargs="*", default=SHARED_DATASETS, help="Subset of the shared datasets")
    p.add_argument("--dataset-id", help="Single-dataset mode, without a manifest")
    p.add_argument("--data-csv", type=Path)
    p.add_argument("--split-file", type=Path)
    p.add_argument("--source", default="")
    p.add_argument("--expected-md5")
    p.add_argument("--allow-md5-mismatch", action="store_true",
                   help="Record an MD5 mismatch in the output instead of stopping")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "divergence_auc.csv")
    p.add_argument("--compare", type=Path, help="Add comparison columns to a file holding both groups' rows")
    args = p.parse_args()

    if args.compare:
        compare(args.compare)
        return
    if not args.version:
        p.error("--version is required")

    rows = []
    if args.manifest:
        root = args.manifest.resolve().parent
        man = pd.read_csv(args.manifest, dtype=str).set_index("dataset_id")
        for dataset_id in args.datasets:
            if dataset_id not in man.index:
                raise SystemExit(f"{dataset_id} is not in {args.manifest}")
            r = man.loc[dataset_id]
            rows.append(run_one(
                dataset_id, args.version, r["source"],
                root / args.data_pattern.format(id=dataset_id),
                root / r["split_file"],
                r["md5"],
                args.allow_md5_mismatch,
            ))
    elif args.dataset_id and args.data_csv and args.split_file:
        rows.append(run_one(args.dataset_id, args.version, args.source,
                            args.data_csv, args.split_file, args.expected_md5,
                            args.allow_md5_mismatch))
    else:
        p.error("give --manifest, or --dataset-id with --data-csv and --split-file")

    write_rows(rows, args.out)


if __name__ == "__main__":
    sys.exit(main())
