# Where the two versions differ, and why

Component A, Step 4, Task 1. Groups 1 (G1) and 7 (G7) prepared the same seven
datasets from the same instructions. This file names every difference between
the two versions, the decision that caused it, and which choice we think is
better justified. The row-level values are in
[`divergence_table.csv`](divergence_table.csv).

**Differences that apply to every dataset**

- **Split seed.** G1 used 42 for the five Week 3 datasets and 332 for Adult and
  Bank Marketing. G7 used 332 throughout. The pool and test rows are therefore
  different random draws even where the clean data is identical. This changes
  the AUC only by sampling noise. Neither choice is better: both are fixed,
  recorded and stratified.
- **Unchanged decisions.** Both groups stratified a 70/30 split before
  cleaning, fitted every cleaning step on the pool only, dropped columns over
  30% missing, and standardised with pool mean and SD (ddof = 0).

## Summary

| dataset | Same clean data? | Main cause of the difference |
|---|---|---|
| adult | No: 48,842 × 96 vs 45,222 × 80 | Missing values imputed (G1) vs rows dropped (G7); different columns dropped |
| bank_marketing | No: 39 vs 41 features | `unknown` imputed with the mode (G1) vs kept as a level (G7) |
| porto_seguro | No: 119 vs 86 features | Different OpenML copies: 42206 has no `ps_calc_*` columns; `ps_car_11_cat` kept vs dropped |
| aps_failure | Yes | Same decisions; only the split seed differs |
| miniboone | Yes | Same decisions; only the split seed differs |
| nomao | Yes | Same decisions; only the split seed differs |
| higgs | No: 1,000,000 vs 98,050 rows | Different OpenML datasets (42769 v3 vs 23512 v2) |

So four of the seven datasets differ in their clean data. For the other three,
the only difference is which rows fall in the pool and which in the test set.

## adult

| Field | G1 | G7 | Decision behind it | Better justified |
|---|---|---|---|---|
| Source | OpenML 1590 v2 | CSV mirror (jbrownlee/Datasets `adult-all.csv`) | Where to download from. The content is the same 48,842 rows. | **G1**: OpenML has a stable ID and version; a personal GitHub mirror can change or vanish. |
| Rows | 48,842 | 45,222 | Missing values in `workclass`, `occupation`, `native-country`: G1 imputed the mode, G7 dropped the 3,620 rows. | **G1**, with a caveat. Dropping rows raises prevalence from 0.239 to 0.248 and removes a group that is not missing at random: most rows with a missing `workclass` also have a missing `occupation`. A "Missing" level would have been better than either choice. |
| Columns dropped | `education-num` | `education`, `fnlwgt` | Which copy of education to keep, and whether a survey weight is a feature. | `education`: a tie, same information. **G7 on `fnlwgt`**: it is a census sampling weight, not a property of the person. |
| Features | 96 | 80 | Follows from the two rows above: `education` one-hot gives 15 dummies against 1 integer column; `fnlwgt` is 1 more. | - |

## bank_marketing

| Field | G1 | G7 | Decision behind it | Better justified |
|---|---|---|---|---|
| Source | OpenML 1461 v1 | CSV mirror (khatrideepti GitHub repo) | Where to download from. The content is the same 45,211 rows. | **G1**: same reason as adult. |
| `unknown` values | Mode-imputed in `job` and `education`; own level in `contact`; kept in `poutcome` | Kept as its own level in all four | Whether `unknown` is a missing value or information. | **G7**: in this dataset `unknown` is informative, and G1 itself treated it as a level for two of the four columns. |
| Features | 39 | 41 | Follows from the row above: G1 has two fewer levels (`job=unknown`, `education=unknown`). | - |
| `duration` | Dropped | Dropped | Both groups dropped it as leakage. | Agree. |

## porto_seguro

| Field | G1 | G7 | Decision behind it | Better justified |
|---|---|---|---|---|
| Source | OpenML 42742 v3 (57 predictors) | OpenML 42206 v2 (37 predictors + `id`) | Which OpenML copy. **42206 does not contain the 20 `ps_calc_*` columns.** | **G1** is the full Kaggle data. The `ps_calc_*` columns are widely reported to carry no signal, so 42206 is a cleaner but pre-filtered copy. Choosing a copy with 20 fewer columns should have been a recorded decision, not an accident of which copy was picked. |
| `ps_car_11_cat` (104 levels) | Pool top-20 levels + `Other` | Dropped (rule: more than 20 levels) | How to handle a high-cardinality categorical. | **G1**: it keeps most of the information at a cost of 20 columns. Both are documented rules. |
| Missing categoricals | Pool mode | Own level | Same choice as adult and bank. | **G7**: a level keeps the fact that the value was missing. |
| Features | 119 | 86 | 20 `ps_calc_*` + 20 `ps_car_11_cat` dummies − 7 extra "missing" levels in G7 = 33. | - |

## aps_failure, miniboone, nomao

The decisions match field by field: the same source, the same columns dropped
(APS: 10 over 30% missing plus the constant `cd_000`), the same imputation, the
same 468 empty MiniBooNE rows removed, and the same Nomao encoding. The final
shape and prevalence are identical. The only difference is the split seed. On
these three datasets, any AUC difference between versions measures split noise
alone, which gives a baseline for judging the other four.

## higgs

| Field | G1 | G7 | Decision behind it | Better justified |
|---|---|---|---|---|
| Source | OpenML 42769 v3: 1,000,000 rows | OpenML 23512 v2: 98,050 rows | Which OpenML dataset called "Higgs". Both have the same 28 features. | **G1** for this project: it is the larger copy that the Week 3 brief lists (47.0% prevalence). Either is defensible as a Higgs sample, because Task 2 uses at most 20,000 pool rows. |
| Missing values | None | 9 cells, median-imputed | Follows from the source. | - |
| Prevalence | 0.4701 | 0.4714 | Follows from the source. | - |

## What these differences did to the AUC

The full results are in [`joint_report.md`](joint_report.md), section 3:

- **Adult, Bank Marketing, Higgs:** despite the different rows, columns and
  sources, the same classifier wins in every run, and gradient boosting's AUC
  moves by at most 0.005.
- **APS, MiniBooNE, Nomao (identical data):** the order is the same too. APS
  logistic regression still differs by 0.037 between the two splits, so split
  noise alone can be as large as a preparation effect.
- **Porto Seguro:** the order of the two classifiers flips in the required
  single run. Over ten pool seeds, logistic regression wins 10 of 10 on Group
  7's version and 5 of 10 on Group 1's, and both AUCs are 0.03-0.04 higher on
  Group 7's version. The ablation (`porto_ablation.py`) shows that the three G7
  decisions above (no `ps_calc_*`, missing as a level, no `ps_car_11_cat`) each
  add a little. Together they account for about half of the gap; the rest comes
  from the different split.
