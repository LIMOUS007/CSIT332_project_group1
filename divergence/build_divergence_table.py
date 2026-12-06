"""
build_divergence_table.py
=========================
CSIT332 Step 4, Component A, Task 1: the divergence table.

One row per group's version of each of the seven datasets both groups prepared.
Values are transcribed from each group's own records:

  G1  manifest.csv and docs/cleaning_decisions.md (this repository)
  G7  manifest.csv and cleaning_decisions.md in ibrahgraphix/csit332_project_group1

OpenML versions were read from the OpenML dataset descriptions. Final rows,
features and prevalence are cross-checked against both manifests when this
script runs (the G7 manifest is read from --g7-manifest if given).

Run (from the repository root)
------------------------------
    python divergence/build_divergence_table.py [--g7-manifest path/to/g7/manifest.csv]
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

COLUMNS = [
    "dataset_id", "version", "source", "raw_rows", "final_rows", "final_features",
    "prevalence", "binarisation", "missing_values", "encoding", "dropped_columns",
]

ROWS = [
    # ---------------------------------------------------------------- adult
    dict(dataset_id="adult", version="G1",
         source="OpenML 1590 v2 (adult)",
         raw_rows=48842, final_rows=48842, final_features=96, prevalence=0.2393,
         binarisation="income stripped of trailing '.'; '>50K' -> 1",
         missing_values="'?' -> missing; 6,465 cells in workclass, occupation, native-country filled with pool mode; 0 rows dropped",
         encoding="8 categoricals one-hot (drop_first) -> 91 dummies; 5 numeric",
         dropped_columns="education-num (integer copy of education)"),
    dict(dataset_id="adult", version="G7",
         source="CSV mirror: raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv",
         raw_rows=48842, final_rows=45222, final_features=80, prevalence=0.2478,
         binarisation="income '>50K' -> 1",
         missing_values="3,620 rows with a missing workclass, occupation or native_country dropped",
         encoding="7 categoricals one-hot (drop_first) -> 75 dummies; 5 numeric",
         dropped_columns="education (text copy of education_num); fnlwgt (survey sampling weight)"),
    # ------------------------------------------------------- bank_marketing
    dict(dataset_id="bank_marketing", version="G1",
         source="OpenML 1461 v1 (bank-marketing)",
         raw_rows=45211, final_rows=45211, final_features=39, prevalence=0.1170,
         binarisation="Class == '2' (subscribed) -> 1",
         missing_values="'unknown' -> missing and filled with pool mode, except contact (own 'Missing' level) and poutcome ('unknown' kept as a level); 0 rows dropped",
         encoding="9 categoricals one-hot (drop_first); 6 numeric",
         dropped_columns="duration (known only after the call; leaks the outcome)"),
    dict(dataset_id="bank_marketing", version="G7",
         source="CSV mirror: raw.githubusercontent.com/khatrideepti/Bank-Marketing-Data-Analysis/master/bank-full.csv",
         raw_rows=45211, final_rows=45211, final_features=41, prevalence=0.1170,
         binarisation="y 'yes' -> 1",
         missing_values="'unknown' kept as its own level in job, education, contact, poutcome; 0 rows dropped",
         encoding="9 categoricals one-hot (drop_first) -> 35 dummies; 6 numeric",
         dropped_columns="duration (known only after the call; leaks the outcome)"),
    # --------------------------------------------------------- porto_seguro
    dict(dataset_id="porto_seguro", version="G1",
         source="OpenML 42742 v3 (porto-seguro)",
         raw_rows=595212, final_rows=595212, final_features=119, prevalence=0.0364,
         binarisation="target '1' (claim filed) -> 1",
         missing_values="2 columns >30% missing dropped; numeric filled with pool median, categorical with pool mode (168,676 cells); 0 rows dropped",
         encoding="_cat and _bin columns (29) treated as categorical, one-hot (drop_first) -> 93 dummies; ps_car_11_cat (104 levels) kept as pool top-20 + Other; 26 numeric",
         dropped_columns="ps_car_03_cat, ps_car_05_cat (>30% missing)"),
    dict(dataset_id="porto_seguro", version="G7",
         source="OpenML 42206 v2 (porto-seguro)",
         raw_rows=595212, final_rows=595212, final_features=86, prevalence=0.0364,
         binarisation="target '1' -> 1",
         missing_values="2 columns >30% missing dropped; numeric filled with pool median (150,398 cells); missing categorical as its own level; 0 rows dropped",
         encoding="11 _cat columns one-hot (drop_first) -> 63 dummies; _bin columns left as 0/1 numeric",
         dropped_columns="ps_car_03_cat, ps_car_05_cat (>30% missing); ps_car_11_cat (>20 levels)"),
    # ---------------------------------------------------------- aps_failure
    dict(dataset_id="aps_failure", version="G1",
         source="OpenML 41138 v1 (APSFailure)",
         raw_rows=76000, final_rows=76000, final_features=159, prevalence=0.0181,
         binarisation="class 'pos' -> 1",
         missing_values="10 columns >30% missing dropped; 548,597 cells in 159 columns filled with pool median; 0 rows dropped",
         encoding="none (all numeric)",
         dropped_columns="ab_000, bk_000, bl_000, bm_000, bn_000, bo_000, bp_000, bq_000, br_000, cr_000 (>30% missing); cd_000 (constant)"),
    dict(dataset_id="aps_failure", version="G7",
         source="OpenML 41138 v1 (APSFailure)",
         raw_rows=76000, final_rows=76000, final_features=159, prevalence=0.0181,
         binarisation="class 'pos' -> 1",
         missing_values="10 columns >30% missing dropped; 548,597 cells in 159 columns filled with pool median; 0 rows dropped",
         encoding="none (all numeric)",
         dropped_columns="ab_000, bk_000, bl_000, bm_000, bn_000, bo_000, bp_000, bq_000, br_000, cr_000 (>30% missing); cd_000 (constant)"),
    # ------------------------------------------------------------ miniboone
    dict(dataset_id="miniboone", version="G1",
         source="OpenML 41150 v1 (MiniBooNE)",
         raw_rows=130064, final_rows=129596, final_features=50, prevalence=0.2816,
         binarisation="signal True -> 1",
         missing_values="468 rows with -999 in all 50 features removed before the split; no other missing values",
         encoding="none (all numeric)",
         dropped_columns="none"),
    dict(dataset_id="miniboone", version="G7",
         source="OpenML 41150 v1 (MiniBooNE)",
         raw_rows=130064, final_rows=129596, final_features=50, prevalence=0.2816,
         binarisation="signal True -> 1",
         missing_values="-999 -> missing; 468 rows with every feature missing dropped; no other missing values",
         encoding="none (all numeric)",
         dropped_columns="none"),
    # ---------------------------------------------------------------- nomao
    dict(dataset_id="nomao", version="G1",
         source="OpenML 1486 v1 (nomao)",
         raw_rows=34465, final_rows=34465, final_features=145, prevalence=0.2856,
         binarisation="Class '1' (records do not match) -> 1",
         missing_values="none present",
         encoding="29 categoricals one-hot (drop_first) -> 56 dummies; 89 numeric",
         dropped_columns="none"),
    dict(dataset_id="nomao", version="G7",
         source="OpenML 1486 v1 (nomao)",
         raw_rows=34465, final_rows=34465, final_features=145, prevalence=0.2856,
         binarisation="Class '1' -> 1",
         missing_values="none present",
         encoding="29 categoricals one-hot (drop_first) -> 56 dummies; 89 numeric",
         dropped_columns="none"),
    # ---------------------------------------------------------------- higgs
    dict(dataset_id="higgs", version="G1",
         source="OpenML 42769 v3 (Higgs)",
         raw_rows=1000000, final_rows=1000000, final_features=28, prevalence=0.4701,
         binarisation="target '0' (background) -> 1",
         missing_values="none present",
         encoding="none (all numeric)",
         dropped_columns="none"),
    dict(dataset_id="higgs", version="G7",
         source="OpenML 23512 v2 (higgs)",
         raw_rows=98050, final_rows=98050, final_features=28, prevalence=0.4714,
         binarisation="target '0' (background) -> 1",
         missing_values="9 cells filled with pool median; 0 rows dropped",
         encoding="none (all numeric)",
         dropped_columns="none"),
]


def check_against_manifest(manifest: Path, version: str) -> list[str]:
    """Final rows, features and prevalence must agree with the group's manifest."""
    problems = []
    with manifest.open(newline="") as fh:
        man = {r["dataset_id"]: r for r in csv.DictReader(fh)}
    for row in (r for r in ROWS if r["version"] == version):
        m = man.get(row["dataset_id"])
        if m is None:
            problems.append(f"{version} {row['dataset_id']}: not in {manifest}")
            continue
        if int(m["final_rows"]) != row["final_rows"]:
            problems.append(f"{version} {row['dataset_id']}: final_rows {row['final_rows']} != manifest {m['final_rows']}")
        if int(m["final_features"]) != row["final_features"]:
            problems.append(f"{version} {row['dataset_id']}: final_features {row['final_features']} != manifest {m['final_features']}")
        if abs(float(m["prevalence"]) - row["prevalence"]) > 0.0006:
            problems.append(f"{version} {row['dataset_id']}: prevalence {row['prevalence']} != manifest {m['prevalence']}")
    return problems


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--g7-manifest", type=Path, help="Group 7's manifest.csv, to cross-check their rows")
    p.add_argument("--out", type=Path, default=HERE / "divergence_table.csv")
    args = p.parse_args()

    problems = check_against_manifest(ROOT / "manifest.csv", "G1")
    if args.g7_manifest:
        problems += check_against_manifest(args.g7_manifest, "G7")
    if problems:
        print("\n".join(problems))
        sys.exit(1)

    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(ROWS)
    print(f"Wrote {args.out} ({len(ROWS)} rows)")


if __name__ == "__main__":
    main()
