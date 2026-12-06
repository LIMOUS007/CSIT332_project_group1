# How much does independent preparation change a dataset?

**CSIT332, Component A: joint report of Groups 1 and 7.** Compiled by Group 1, reviewed by Group 7.

## 1. What differed

Both Component A groups prepared seven of the same datasets from the same
written instructions: adult, bank_marketing, porto_seguro, aps_failure,
miniboone, nomao and higgs. Table 1 compares the two versions of each.

**Table 1. Final shape of each version.** G1 = Group 1, G7 = Group 7.

| dataset | rows G1 | rows G7 | features G1 | features G7 | prevalence G1 | prevalence G7 |
|---|---|---|---|---|---|---|
| adult | 48,842 | 45,222 | 96 | 80 | 0.239 | 0.248 |
| bank_marketing | 45,211 | 45,211 | 39 | 41 | 0.117 | 0.117 |
| porto_seguro | 595,212 | 595,212 | 119 | 86 | 0.036 | 0.036 |
| aps_failure | 76,000 | 76,000 | 159 | 159 | 0.018 | 0.018 |
| miniboone | 129,596 | 129,596 | 50 | 50 | 0.282 | 0.282 |
| nomao | 34,465 | 34,465 | 145 | 145 | 0.286 | 0.286 |
| higgs | 1,000,000 | 98,050 | 28 | 28 | 0.470 | 0.471 |

Four of the seven datasets came out different. APS Failure, MiniBooNE and Nomao
are identical in their clean data. Even on those three, the frozen split
differs, because Group 1 used seed 42 for its Week 3 datasets and Group 7 used
332. The full divergence table, with source, binarisation, missing values,
encoding and dropped columns for all 14 versions, is in
`divergence_table.csv`.

## 2. Why

Every difference traces back to one of four decisions:

1. **Which copy of the data to download.**
   - **Higgs:** Group 1 used OpenML 42769 (1,000,000 rows); Group 7 used OpenML 23512 (98,050 rows). Both copies are named "Higgs".
   - **Porto Seguro:** Group 1 used OpenML 42742; Group 7 used 42206. We found that 42206 lacks the 20 `ps_calc_*` columns of the original competition data. The instructions name a dataset, not a file, so "the same dataset" was not well defined.
   - **Adult and Bank Marketing:** Group 7 downloaded CSV mirrors from personal GitHub repositories, which contain the same rows as the OpenML copies Group 1 used.
2. **Missing rows: impute or drop.** Group 1 imputed Adult's missing categoricals with the pool mode. Group 7 dropped the 3,620 incomplete rows, which raised prevalence from 0.239 to 0.248.
3. **Whether `unknown` or missing is information.** Group 7 kept missing categoricals as their own level in Bank Marketing and Porto Seguro. Group 1 mostly imputed the mode.
4. **Which columns to drop.**
   - **Adult:** the groups kept different copies of `education`, and Group 7 also dropped the survey weight `fnlwgt`.
   - **Porto Seguro:** Group 7 dropped `ps_car_11_cat`, which has 104 levels; Group 1 kept its 20 most common levels.

Both groups applied their rules consistently and documented them. The
differences come from gaps in the shared instructions, not from mistakes. Our
view of which choice is better justified in each case is in `differences.md`.
In short:
- Group 1 is better on sources (OpenML IDs over mirrors) and on keeping rows and columns.
- Group 7 is better on treating `unknown` as a level and on dropping `fnlwgt`.

## 3. How much it changed the AUC

**Method.** For each version, we took the study pool from that version's own
split file, capped at a stratified 20,000 rows. We fitted Component B's
logistic regression (LR) and gradient boosting (GB), in a `StandardScaler`
pipeline with B's exact settings, and scored AUC on that version's frozen test
set, capped at a stratified 10,000 rows with B's own seed (332). This test
subset is exactly the one Component B scores truth on.

The required single run uses pool seed 42 (`divergence_auc.csv`). Because one
20,000-row sample can be unlucky, we repeated every fit with ten further pool
seeds and report their mean (`divergence_auc_seeds.csv`).

As checks:
- Group 1's AUCs agree with Component B's asymptotic truth values to within
  0.001. For example, Adult LR is 0.9034 here against 0.9030 in B's
  `truth_adult.csv`.
- Group 7's seven datasets were rebuilt from their own scripts with their
  recorded package versions. All seven reproduce Group 7's committed split files
  exactly (row for row), along with their row counts, feature counts and
  prevalence. Adult, bank_marketing and higgs also reproduce Group 7's file MD5s.
  The other four differ in the CSV bytes; this is most likely last-digit float
  formatting, since the content is otherwise the same.

**Table 2. AUC on each version: single run (pool seed 42), and the mean of ten pool seeds.**

| dataset | LR G1 | LR G7 | GB G1 | GB G7 | better G1 | better G7 | same order (seed 42) | mean LR diff | mean GB diff | GB wins in 10 seeds, G1 / G7 |
|---|---|---|---|---|---|---|---|---|---|---|
| adult | 0.903 | 0.903 | 0.923 | 0.928 | GB | GB | yes | −0.000 | −0.004 | 10 / 10 |
| bank_marketing | 0.764 | 0.764 | 0.791 | 0.793 | GB | GB | yes | +0.001 | −0.001 | 10 / 10 |
| porto_seguro | 0.562 | 0.604 | 0.536 | 0.618 | **LR** | **GB** | **no** | −0.041 | −0.027 | **5 / 0** |
| aps_failure | 0.946 | 0.933 | 0.986 | 0.984 | GB | GB | yes | +0.037 | −0.002 | 10 / 10 |
| miniboone | 0.963 | 0.964 | 0.982 | 0.981 | GB | GB | yes | −0.001 | +0.001 | 10 / 10 |
| nomao | 0.987 | 0.988 | 0.994 | 0.994 | GB | GB | yes | −0.001 | −0.000 | 10 / 10 |
| higgs | 0.684 | 0.681 | 0.797 | 0.794 | GB | GB | yes | +0.003 | +0.003 | 10 / 10 |

Differences are G1 − G7.

**What Table 2 shows.**

- **On six of seven datasets the preparation did not matter for the result.**
  The two classifiers keep their order in every run (the single run and all
  ten seeds, on both versions), and GB's AUC moves by at most 0.005. The Adult and Bank Marketing versions differ in
  rows, columns and missing-value policy, but the classifiers barely notice.
  Higgs is a tenth of the size in Group 7's copy, but at a 20,000-row pool that
  makes no difference either.
- **Porto Seguro is the exception.** In the required single run, the two
  versions disagree on which classifier is better: LR wins on Group 1's version,
  GB on Group 7's.
  - The repeated runs give a more precise picture. On Group 7's version LR wins
    in all ten pool samples, with AUC about 0.03–0.04 higher than on Group 1's
    for both classifiers. On Group 1's version the order is a coin flip (GB wins
    5 of 10).
  - So the single-run "flip" happened partly by chance, but the underlying
    effect is real. Preparation changed both how predictable Porto Seguro is and
    how reliably its two classifiers can be ranked. A study that ran on one
    version, at one sample, could reach either conclusion.
- **Split noise can be as large as preparation.** APS Failure is identical in
  both versions apart from the split, yet LR's mean AUC differs by 0.037. With
  1.8% prevalence the 10,000 test rows hold only about 180 positives, and LR is
  unstable on APS's heavy-tailed counters (its seed-to-seed SD is 0.008–0.015).
  The test rows a group happens to freeze can move a number as much as a
  cleaning decision does.

**Which decision moves Porto Seguro?** We rebuilt Group 1's Porto Seguro with
Group 7's decisions switched on one at a time, on Group 1's split and test rows
(`porto_ablation.py`, ten pool seeds each).

**Table 3. Porto Seguro ablation, mean AUC over ten pool seeds.**

| variant | features | LR | GB | GB wins |
|---|---|---|---|---|
| Group 1 decisions | 119 | 0.570 | 0.564 | 5 / 10 |
| + drop `ps_calc_*` | 99 | 0.575 | 0.569 | 3 / 10 |
| + missing as its own level | 126 | 0.578 | 0.571 | 2 / 10 |
| + drop `ps_car_11_cat` | 99 | 0.575 | 0.565 | 4 / 10 |
| all three (Group 7's decisions) | 86 | 0.590 | 0.574 | 1 / 10 |

- **Each decision helps a little, and they add up.**
  - Removing the 20 noise columns and keeping missingness as information each
    raise LR by about 0.005–0.008.
  - Together, the three decisions raise LR by 0.020 and GB by 0.010, and LR
    then wins 9 of 10 runs, as on Group 7's version.
- **The remaining gap is the split.** About 0.02 of the gap to Group 7's own
  numbers is left over, which is consistent with the different split and test
  rows: the same kind of split noise seen on APS.

## 4. Conclusion

Two groups following the same instructions produced different data for four
of seven datasets. The causes were:
- which copy of the data was downloaded
- whether missing values were imputed, dropped or kept as a level
- which columns were dropped

For six datasets this changed nothing that matters: the same classifier wins
every time, and GB's AUC moves by under 0.005. The one larger shift, LR on APS
Failure, happened on identical data and comes from the split, not the preparation. For Porto Seguro, a low-signal and low-prevalence
dataset, the preparation shifted AUC by 0.03–0.04 and changed how consistently
the two classifiers can be ranked, enough that a single run on each version
gave opposite answers. Preparation matters most exactly where the project's
question is hardest: when classifiers are close and the signal is weak.

For future preparation instructions, three things would remove most of these
differences: name the exact OpenML ID and version, state one missing-value
policy, and state one rule for high-cardinality categoricals. The split seed
should also be fixed project-wide.

**Limitations.**
- **Two classifiers only.** Five of Component B's six classifiers were not
  compared; a more flexible model might react differently to the preparation
  differences.
- **Pool noise is measured; test-set noise is not.** Ten pool seeds measure the
  noise from the 20,000-row pool sample, but each version still has only one
  test set. The APS result shows that test-set noise can be of the same size as
  the effects measured.
- **Sample size.** A 20,000-row pool hides effects that would appear with the
  full data, such as the Higgs size difference. It also says nothing directly
  about the small samples (n = 50 to 2,000) that Component B studies, where
  preparation effects could be larger or smaller.
- **Byte-level reproduction.** Four of Group 7's files did not reproduce their
  MD5s byte for byte, although their splits, shapes and prevalence did. The AUCs
  for those four come from our rebuild, not from Group 7's original files.

## Reproducibility

- **Code and data:**
  - `divergence/run_auc.py` (Table 2, single run)
  - `divergence/seed_check.py` (ten seeds)
  - `divergence/porto_ablation.py` (Table 3)
  - `divergence/build_divergence_table.py` (`divergence_table.csv`)
  - Commands are in `divergence/README.md`.
- **Environments:**
  - Group 1: Python 3.11.9, numpy 2.4.6, pandas 3.0.6, scikit-learn 1.9.1.
  - Group 7's rebuild: Python 3.13.0, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1.
- **Machine and run time:** Windows 11, 16 threads, 28 GB RAM. Measured on a
  fresh copy:
  - regenerating Group 1's ten datasets: 8.5 minutes
  - AUC run: 1.3 minutes per group
  - ten-seed check: 4 minutes per group
  - ablation: 2 minutes

  All outputs reproduce byte for byte from a fresh copy.
