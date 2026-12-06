# CSIT332 ML Course Project — Group 1

## Project
**Are published classifier comparisons reliable?**

CSIT332 · Principles of Machine Learning · semester research project, split
across the whole class in four components.

## Objective
Papers routinely compare a handful of classifiers on a few hundred samples and
declare a winner. The project measures how often that winner is wrong, and
builds a tool that tells a researcher how much data they need to choose
between models.

The idea: take a large real dataset and treat it as the whole population. With
abundant data, work out each classifier's *true* performance. Then simulate
thousands of small studies drawn from the same data, let each one pick a
winner the way a real researcher would, and count how often it picks the wrong
one.

## Group
Group 1 — **Component A, The Engine**

## Members

| Member | Roll No. |
|---|---|
| Soummil Goel | 240889 |
| Sheikh Mohsin | 240341 |
| Tejas Bhardwaj | 240324 |
| Priyansha Arora | 240435 |

All four members work on Component A together.

## Assigned component: A — The Engine

What we own: **datasets, the frozen split, the subsample generator, the truth arm.**

### 1. Datasets
About 40 large real datasets, chosen to vary deliberately in class imbalance,
dimensionality and separability. Each gets a written binarisation rule. The
register (20 profiled, 10 prepared) is in
[`docs/dataset_register.xlsx`](docs/dataset_register.xlsx) (table only), built
from [`docs/dataset_register.md`](docs/dataset_register.md) (table plus notes).

### 2. The frozen split
Each dataset is divided 70 / 30 once, permanently. The 30% is the truth test
set and is never touched again by anything. The 70% is the study pool.

### 3. The subsample generator
Every simulated study is defined by three keys — and the same three always
return exactly the same rows, on any machine, forever:

| Key | Values |
|---|---|
| `dataset_id` | which population |
| `n_sub` | 50, 100, 200, 500, 1000, 2000 |
| `replicate_id` | 1 to 1000 |

Draws come from the study pool only; the study arm never sees the frozen 30%.

### 4. The truth arm
1. **Split once, permanently.** (Step 2 above.)
2. **Train ten times, not once.** Fit each classifier on ten different 90%
   subsets of the study pool. A single fit would give a truth value that is
   itself noisy.
3. **Average to get truth.** Every fit is evaluated on the same frozen 30%.
   The mean AUC across the ten fits is that classifier's true value.
4. **Check that truth deserves the name.** The spread across the ten fits must
   be under ±0.005. Also fit at 40 / 60 / 80 / 100% of the pool — if the
   learning curve is still climbing, the dataset is dropped.

The thresholds in step 4 are written into the pre-registration **before any
results exist**, so no dataset can ever be dropped for being inconvenient.

## Dataset

Dataset pool: 20 candidates profiled, 10 of them prepared (listed in
[`manifest.csv`](manifest.csv)). The full register with
source links, target/binarisation rules and quality flags is in
[`docs/dataset_register.md`](docs/dataset_register.md).

Raw datasets are not stored in this repository; they are pulled from the
OpenML / UCI / Kaggle links in the register. Each prepared dataset is rebuilt by
its script in `prep/`. The clean CSVs are too large for GitHub and stay local;
only the frozen split files (`data/<name>_split.json`) are committed. Cleaning
decisions are recorded in
[`docs/cleaning_decisions.md`](docs/cleaning_decisions.md).

## Reflection — dataset selection

The “Binary target, or a target with a stated binarisation rule” criterion was the hardest to apply because, for many datasets, there were multiple possible target columns and several ways in which a target could be binarised. We had to examine the dataset as a whole to determine which column would be the most suitable target and then decide on an appropriate binarisation rule, and we are still not completely certain that we have chosen the best option for every dataset. To make the selection process more efficient, we first applied the basic filters, such as minimum number of rows and data format, so that we did not spend time evaluating datasets that clearly failed the requirements. Each group member then collected around 10 potential datasets, giving us approximately 40 candidates in total, from which we selected the 20 that we found most suitable and interesting for further consideration. Thus, around 20 datasets were rejected during the selection process, primarily because we chose to focus on the candidates that were most relevant and interesting to our group.

## Repository Structure

- `docs/` — project documentation
  - `dataset_register.md` — candidate dataset table with sources and caveats
  - `dataset_register.xlsx` — the register table alone, for submission
    (rebuild with `python docs/build_register_xlsx.py` after editing the `.md`)
  - `cleaning_decisions.md` — every cleaning decision, per dataset
- `prep/` — one preparation script per dataset (`prepare_<name>.py`)
- `data/` — prepared datasets. `<name>_clean.csv` is git-ignored (regenerate
  with the prep script); `<name>_split.json` (frozen 70/30 split) is committed
- `manifest.csv` — hand-over to Component B: one row per prepared dataset
- `check_dataset.ipynb` — checks one prepared dataset (format, standardisation,
  split, leakage); its section 9 checks all ten against `manifest.csv`
- `requirements.txt` — the exact package versions behind the manifest MD5s
- `divergence/` — Step 4 joint study with Group 7: how independent preparation
  changed the seven datasets both groups prepared, and whether it changed the
  AUC (see [`divergence/README.md`](divergence/README.md))

## Setup

```bash
git clone https://github.com/LIMOUS007/CSIT332_project_group1.git
cd CSIT332_project_group1
conda create -n ml-project python=3.11 -c conda-forge
conda activate ml-project
pip install -r requirements.txt openpyxl
```

OpenML downloads are cached locally by the `openml` package.

Regenerate a prepared dataset (writes `data/<name>_clean.csv` and
`data/<name>_split.json`; reruns are byte-identical):

```bash
python prep/prepare_adult.py
python prep/prepare_diabetes130.py
python prep/prepare_kick.py
python prep/prepare_bank_marketing.py
python prep/prepare_covertype.py
# Week 3
python prep/prepare_porto_seguro.py
python prep/prepare_aps_failure.py
python prep/prepare_miniboone.py
python prep/prepare_nomao.py
python prep/prepare_higgs.py
```

[`manifest.csv`](manifest.csv) is the hand-over to Component B: one row per
prepared dataset with its `dataset_id`, script, source, final shape,
prevalence, split file and seed, the MD5 of the clean CSV, and who prepared it.
A rerun should reproduce that MD5 exactly.

### Step 4: divergence study

With the clean CSVs regenerated, run the AUC check on Group 1's versions of
the seven shared datasets and rebuild the divergence table:

```bash
python divergence/run_auc.py --manifest manifest.csv --version G1
python divergence/build_divergence_table.py
```

Details, including how Group 7 runs the same script on its versions, are in
[`divergence/README.md`](divergence/README.md).

## Reproducibility

The MD5s in `manifest.csv` were produced with Python 3.11.9 on Windows 11 and
the exact package versions in [`requirements.txt`](requirements.txt)
(`pip install -r requirements.txt`). Other pandas / numpy versions can format
floats differently and change the MD5 even when the data is the same.

Checked on 6 December 2026 from a fresh copy of the repository with a new
virtual environment built only from `requirements.txt`. All ten prep scripts
reproduced their manifest MD5s, the split files were unchanged, and the Step 4
outputs in `divergence/` came out byte-identical. Regenerating all ten datasets
takes about 8.5 minutes on a 16-thread laptop once the OpenML files are cached.

## Status

**Final (December 2026).** Component A's work for the project is complete.

- [x] 20 candidate datasets profiled and recorded in the dataset register
- [x] Frozen 70 / 30 split per dataset — 10 datasets (Week 2: Adult, Diabetes 130, Kick,
      Bank Marketing, Covertype; Week 3: Porto Seguro, APS Failure, MiniBooNE, Nomao,
      Higgs; see [`docs/cleaning_decisions.md`](docs/cleaning_decisions.md))
- [x] Hand-over manifest for Component B ([`manifest.csv`](manifest.csv))
- [x] Subsample generator and truth arm: implemented by Component B in its
      pipeline ([rk4500/CSIT332-Component-B](https://github.com/rk4500/CSIT332-Component-B)),
      with draws seeded from (`dataset_id`, `n_sub`, `replicate_id`) and truth on the frozen 30%
- [x] Step 4: divergence table, AUC check and joint report with Group 7
      ([`divergence/`](divergence/README.md))

Not done, against the original Component A plan:
- The register was not extended from 20 toward ~40 datasets. Ten datasets were
  prepared (five in Week 2, five in Week 3).
- No separate pre-registration document is in this repository. The truth-arm
  thresholds (spread under ±0.005, learning-curve check) are applied in
  Component B's pipeline.
