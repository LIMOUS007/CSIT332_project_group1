# Cleaning Decisions - Component A, Group 1 (Weeks 2-3)

Every dataset is prepared by its own script in `prep/`, which writes:

- `data/<name>_clean.csv` - features `f1..fk`, standardised with the study
  pool's mean and population SD (so pool rows have mean 0 / SD 1 and test rows
  are close to it), plus the binary target `y`. **Not committed** (too large for
  GitHub; regenerate by running the script).
- `data/<name>_split.json` - the frozen, stratified 70/30 split stored as row
  indices into the clean CSV, plus the CSV's MD5. **Committed**, so the split is
  fixed even if a library upgrade changes how it would be recomputed.

Each split seed is recorded per dataset in the table below and inside its
`_split.json`.

Every `_split.json` has the same fields: `dataset, openml_id, seed, test_size,
n_total, n_pool, n_test, prevalence, pool_prev, test_prev, min_feasible_n_sub,
csv_md5, pool_idx, test_idx`, with both index lists sorted. MiniBooNE adds
`n_shipped` and `n_dropped_empty_rows`. In Week 3 the Bank Marketing and
Covertype split files were rewritten from their old field names
(`name, md5, train_indices, test_indices`) to these. Adult, Diabetes 130 and
Kick gained `min_feasible_n_sub`. The rows in every pool and test set are
unchanged, and so is every clean-CSV MD5; `check_dataset.ipynb` section 9
checks all ten against `manifest.csv`.

## Shared pipeline

All scripts follow the same steps, in this order:

1. Download from OpenML.
2. Binarise the target; assert the prevalence matches the register.
3. Stratified 70/30 split; assert pool and test prevalence are within 0.5 pp of overall.
   The split needs only `y`, so it comes before anything is learned from the
   features. No rows are dropped after this, so the indices stay valid.
4. Drop identifier and duplicate columns.
5. Recode sentinels (`?`, etc.) to missing; drop columns with **>30% missing in the pool**.
6. Impute the rest with the **pool** median (numeric) or mode (categorical) (exceptions noted per dataset). No rows are dropped.
7. One-hot encode categoricals with `drop_first=True` (Kick: top-20 levels counted on the pool).
8. Cast to float, drop columns with zero variance **in the pool**.
9. Standardise with the **pool** mean and SD (`ddof=0`) and rename columns `f1..fk`.
10. Sanity checks (no NaN or inf, `y` in {0,1}, all float64, pool mean 0 / SD 1), then save the CSV and the split.

Every step that learns from the data (steps 5, 6, 7, 8, 9) uses pool rows only,
so the frozen 30% test rows never influence the cleaned values.

## Profile table

The machine-readable hand-over for Component B is [`manifest.csv`](../manifest.csv)
(script, source, split file, seed and clean-CSV MD5 per dataset; package
versions in [`requirements.txt`](../requirements.txt)).

**Smallest feasible n_sub** is the smallest of 50, 100, 200, 500, 1000, 2000
whose draw holds at least five positives, with positives = round(n_sub x
prevalence). Component B skips every smaller sample size for that dataset.

| dataset_id | Dataset | OpenML ID | Prepared by | Final rows | Final features | Prevalence | Pool / test | Split seed | Smallest feasible n_sub |
|---|---|---|---|---|---|---|---|---|---|
| adult | Adult / Census Income | 1590 | Sheikh Mohsin | 48,842 | 96 | 0.2393 | 34,189 / 14,653 | 332 | 50 |
| diabetes130 | Diabetes 130-US Hospitals | 4541 | Soummil Goel | 101,766 | 133 | 0.1116 | 71,236 / 30,530 | 42 | 50 |
| kick | Don't Get Kicked | 41162 | Soummil Goel | 72,983 | 180 | 0.1230 | 51,088 / 21,895 | 42 | 50 |
| bank_marketing | Bank Marketing | 1461 | Priyansha Arora | 45,211 | 39 | 0.1170 | 31,647 / 13,564 | 332 | 50 |
| covertype | Covertype | 1596 | Tejas Bhardwaj | 581,012 | 54 | 0.4876 | 406,708 / 174,304 | 332 | 50 |
| porto_seguro | Porto Seguro Safe Driver | 42742 | Soummil Goel | 595,212 | 119 | 0.0364 | 416,648 / 178,564 | 42 | **200** |
| aps_failure | APS Failure (Scania Trucks) | 41138 | Soummil Goel | 76,000 | 159 | 0.0181 | 53,200 / 22,800 | 42 | **500** |
| miniboone | MiniBooNE | 41150 | Sheikh Mohsin | 129,596 | 50 | 0.2816 | 90,717 / 38,879 | 42 | 50 |
| nomao | Nomao | 1486 | Priyansha Arora | 34,465 | 145 | 0.2856 | 24,125 / 10,340 | 42 | 50 |
| higgs | Higgs | 42769 | Tejas Bhardwaj | 1,000,000 | 28 | 0.4701 | 700,000 / 300,000 | 42 | 50 |

Prevalences of the five Week 3 datasets were verified against the register:
Porto Seguro 0.0364, APS 0.0181, Nomao 0.2856 and Higgs 0.4701 match exactly.
MiniBooNE matches on the shipped file (0.2806); the cleaned file is 0.2816
because 468 empty rows, mostly negatives, are removed (see its section).

- Porto Seguro, 0.0364: n_sub 100 gives round(3.64) = 4 positives (too few); 200 gives 7.
- APS Failure, 0.0181: n_sub 200 gives round(3.62) = 4 positives (too few); 500 gives 9.

---

## Adult / Census Income (OpenML 1590), prepared by Sheikh Mohsin

**Script:** `prep/prepare_adult.py`

- **Target:** `income.strip().rstrip('.') == '>50K'` -> 1, else 0. Prevalence 0.2393 (11,687 of 48,842).
  - The raw target uses two spellings of each class (`>50K` and `>50K.`, from the original train and test files). Stripping the trailing period is essential; without it prevalence comes out at 0.1605.
- **Missing values:**
  - Sentinel `?` recoded to missing. No column exceeded 30%, so none dropped.
  - Filled 6,465 cells in 3 columns with the mode: `workclass` 2,799 (5.73%, `Private`), `occupation` 2,809 (5.75%, `Prof-specialty`), `native-country` 857 (1.75%, `United-States`). Rows dropped: 0.
- **Categoricals:** 8 columns one-hot encoded -> 91 dummy columns (`workclass` 7, `education` 15, `marital-status` 6, `occupation` 13, `relationship` 5, `race` 4, `sex` 1, `native-country` 40). All cardinalities < 50.
- **Dropped columns:** `education-num`: integer encoding of `education`, same information (see `docs/dataset_register.md`).
- **Zero-variance columns:** none.
- **Final:** 48,842 rows, 96 features (5 numeric - `age`, `fnlwgt`, `capital-gain`, `capital-loss`, `hours-per-week` - plus 91 dummies), prevalence 0.2393, seed 332. Pool 34,189 / test 14,653, both at prevalence 0.2393.
- **Licence:** CC BY 4.0 (UCI 2).

---

## Diabetes 130-US Hospitals (OpenML 4541), prepared by Soummil Goel

**Script:** `prep/prepare_diabetes130.py` (dataset_id `diabetes130`)

- **Target:** `readmitted == '<30'` (readmitted within 30 days) -> 1; `>30` and `NO` -> 0. Raw counts NO 54,864 / >30 35,545 / <30 11,357; prevalence 0.1116 (11,357 of 101,766).
- **Missing values:**
  - Sentinels recoded to missing: `?` (all columns), `Unknown/Invalid` in `gender` (3 rows), and `None` in `max_glu_serum` / `A1Cresult`, where it means "test not performed" (the register counts that as missing).
  - Columns dropped (>30% missing): `weight` 96.86%, `max_glu_serum` 94.75%, `A1Cresult` 83.28%, `medical_specialty` 49.08%, `payer_code` 39.56%.
  - Filled 4,078 cells in 5 columns with the mode: `race` 2,273 (Caucasian), `gender` 3 (Female), `diag_1` 21, `diag_2` 358, `diag_3` 1,423 (Circulatory). Rows dropped: 0.
- **Recoding before encoding:**
  - `age` brackets (`[70-80)`) -> bracket midpoint (75), kept as one numeric column since the brackets are ordered.
  - `diag_1/2/3` had 717 / 749 / 790 raw ICD-9 codes. Each was mapped to the 9 diagnosis groups used by Strack et al. (2014), the paper that released the dataset: Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal, Genitourinary, Neoplasms, Other.
  - `admission_type_id`, `discharge_disposition_id`, `admission_source_id` are lookup codes, not quantities, so they are treated as categorical.
- **Categoricals:** 33 columns one-hot encoded -> 127 dummy columns.
- **Dropped columns:** `encounter_id`, `patient_nbr` (identifiers); the five >30%-missing columns above.
- **Zero-variance columns:** `examide` and `citoglipton` have a single value (`No`), so they produce no dummy columns.
- **Constant in the pool:** `admission_source_id_13`, `acetohexamide_Steady` and `troglitazone_Steady` are non-zero only in test rows, so they carry no information for training and are dropped.
- **Final:** 101,766 rows, 133 features (9 numeric + 124 dummies), prevalence 0.1116, seed 42. Pool 71,236 / test 30,530, both at prevalence 0.1116.
- **Caveats:**
  - Rows are encounters, not patients: 71,518 unique patients across 101,766 rows. The same patient can appear in both the pool and the test set. We kept every row to stay consistent with the register's shipped row count.
  - `discharge_disposition_id` includes "expired" codes. Those patients cannot be readmitted, so they are always `y = 0`. This is known at discharge, so it is not leakage, but it makes some rows trivially predictable.

---

## Don't Get Kicked (OpenML 41162), prepared by Soummil Goel

**Script:** `prep/prepare_kick.py`

- **Target:** `IsBadBuy` - already binary (stored as a category); `'1'` -> 1. Prevalence 0.1230 (8,976 of 72,983).
- **Missing values:**
  - No sentinel values in this file; missing values are real NaN.
  - Columns dropped (>30% missing): `PRIMEUNIT` 95.32%, `AUCGUART` 95.32%.
  - `WheelType` (3,174) and `Trim` (2,360): missing filled with its own category `Missing`, not the mode. A missing wheel type is a known strong signal of a bad buy, so filling it with the mode would erase real information.
  - Numeric columns filled with the median: four `MMRAcquisition*` prices (18 each), four `MMRCurrent*` prices (315 each), `VehBCost` (68).
  - Categorical columns filled with the mode: `SubModel` 8, `Color` 8, `Transmission` 9, `Nationality` 5, `Size` 5, `TopThreeAmericanName` 5.
  - Total 6,974 cells filled; rows dropped: 0.
- **Recoding before encoding:** `Transmission` values `Manual` and `MANUAL` merged (upper-cased) -> 2 levels.
- **High-cardinality columns** (>50 levels): keep the 20 most frequent levels, group the rest as `Other`:
  - `Model` 1,063 levels (top 20 cover 31.4% of rows)
  - `SubModel` 863 levels (54.1%)
  - `Trim` 135 levels (84.4%)
- **Categoricals:** 12 columns one-hot encoded -> 166 dummy columns.
- **Dropped columns:**
  - `BYRNO`: buyer identifier
  - `VNZIP1`: vendor ZIP code, identifier-like, location already covered by `VNST`
  - `WheelTypeID`: numeric code duplicating `WheelType`
  - `VehYear`: duplicates `VehicleAge` (purchase year - `VehYear`)
  - `PRIMEUNIT`, `AUCGUART`: >30% missing
- **Zero-variance columns:** none.
- **Final:** 72,983 rows, 180 features (14 numeric + 166 dummies), prevalence 0.1230, seed 42. Pool 51,088 / test 21,895, both at prevalence 0.1230.
- **Caveats:**
  - The register lists 30 features; OpenML ships 32 predictors (the extra two are `WheelTypeID` and `VehYear`).
  - Some `MMR*` price columns contain 0, which is likely a "price unknown" sentinel in the original Kaggle data. These are left as-is (not recoded) and flagged here.

---

## Bank Marketing (OpenML 1461), prepared by Priyansha Arora

**Script:** `prep/prepare_bank_marketing.py` (dataset_id `bank_marketing`)

- **Target:** Converted term deposit subscription (`Class == '2'`) -> 1, else 0. Prevalence 0.1170 (5,289 of 45,211).
- **Dropped columns:** `V12` (`duration`): call length, only known after the call ends, so it leaks the outcome (UCI's documentation says to drop it for realistic models).
- **Missing values:** Replaced `unknown` and `?` sentinels with NaN, except `V16` (`poutcome`), where `unknown` means "not in a previous campaign" and is kept as a real level. `V9` (`contact`, 28.8% unknown) gets its own `Missing` category instead of the mode, since the unknowns cluster in the early calls. Imputed numerical columns with median and categorical with mode. No columns exceeded 30% missing, so none were dropped.
- **Categoricals:** One-hot encoded categorical features using `pd.get_dummies(drop_first=True)`.
- **Final:** 45,211 rows, 39 standardized features (f1..fk), binary target y in {0, 1}, stratified 70/30 split with seed 332. Pool 31,647 / test 13,564, both at prevalence 0.1170.

---

## Covertype (OpenML 1596), prepared by Tejas Bhardwaj

**Script:** `prep/prepare_covertype.py`

- **Target:** `class == 2` -> 1; classes 1, 3, 4, 5, 6 and 7 -> 0. Positive count: 283,301 of 581,012 rows; prevalence 0.4876.
- **Missing values:** No missing feature cells found. No rows or columns were dropped for missingness.
- **Feature types:** The 54 source features comprise 10 numerical terrain/cartographic measurements and 44 binary indicators: 4 wilderness-area indicators and 40 soil-type indicators. OpenML exposes the indicator columns as categorical types; the script converts their existing numeric values to numeric columns.
- **Categoricals:** No additional one-hot encoding was needed because the wilderness-area and soil-type indicators are already separate columns.
- **Dropped columns:** None reported in the successful run; all 54 source features were retained.
- **Zero-variance columns:** None removed; final feature count remains 54.
- **Standardisation:** Features converted to float64, standardised using population SD (`ddof=0`), and renamed `f1` through `f54`. Target is stored as binary `y`.
- **Final:** 581,012 rows, 54 features, prevalence 0.4876, split seed 332. Pool 406,708 / test 174,304; both reported at prevalence 0.4876.
- **Split integrity:** Stratified 70/30 split saved in `data/covertype_split.json`; clean CSV is regenerated by running the script and is not committed.
- **Licence:** CC BY 4.0.

---

# Week 3 datasets

The five datasets below were assigned to Group 1 in Week 3 to extend coverage:
two low-prevalence datasets (Porto Seguro 3.6%, APS Failure 1.8%) and three
balanced-to-moderate ones (MiniBooNE 28.2%, Nomao 28.6%, Higgs 47.0%). They follow the same shared pipeline, all use split seed 42 (the seed of the Week 2 Diabetes and Kick scripts), and
each `_split.json` also records `min_feasible_n_sub`.

---

## Porto Seguro Safe Driver (OpenML 42742), prepared by Soummil Goel

**Script:** `prep/prepare_porto_seguro.py` (dataset_id `porto_seguro`)

- **Target:** `target` - already binary (stored as a category); `'1'` (driver filed a claim within the year) -> 1. Prevalence 0.0364 (21,694 of 595,212).
- **Missing values:**
  - Kaggle codes missing as `-1`. OpenML version 3 has already turned every `-1` into NaN; the script asserts that no `-1` remains.
  - Columns dropped (>30% missing in the pool): `ps_car_03_cat` 69.09%, `ps_car_05_cat` 44.75%.
  - Filled with the pool median (numeric): `ps_reg_03` 107,772 (18.1%), `ps_car_14` 42,620 (7.2%), `ps_car_11` 5, `ps_car_12` 1.
  - Filled with the pool mode (categorical): `ps_car_07_cat` 11,489, `ps_ind_05_cat` 5,809, `ps_car_09_cat` 569, `ps_ind_02_cat` 216, `ps_car_01_cat` 107, `ps_ind_04_cat` 83, `ps_car_02_cat` 5.
  - Total 168,676 cells filled; rows dropped: 0.
- **Feature types:** the column suffix decides the type. `_cat` columns are nominal codes and `_bin` columns are binary flags, so both are treated as categorical. Everything else (`ps_ind_01/03/14/15`, `ps_reg_*`, `ps_car_11-15`, `ps_calc_01-14`) is numeric.
- **High-cardinality columns** (>50 levels; same rule as Kick): `ps_car_11_cat` 104 levels -> pool top 20 kept (cover 50.7% of pool rows), the rest grouped as `Other`.
- **Categoricals:** 29 columns one-hot encoded with `drop_first=True` -> 93 dummy columns.
- **Dropped columns:** the two >30%-missing columns above. There is no identifier column (Kaggle's `id` is not in the OpenML copy).
- **Zero-variance columns:** none.
- **Final:** 595,212 rows, 119 features (26 numeric + 93 dummies), prevalence 0.0364, seed 42. Pool 416,648 / test 178,564, both at prevalence 0.0364.
- **Smallest feasible n_sub:** 200 (round(100 x 0.0364) = 4 positives is below 5).
- **Caveats:**
  - OpenML ships 57 predictors; the register lists 55.
  - The 20 `ps_calc_*` columns are widely reported (Kaggle competition) to carry no signal. They are kept, since dropping features on the basis of outcome information is not this component's job, but they make the dataset noisier than its feature count suggests.
  - Kaggle competition origin; cite the OpenML-hosted copy (see the register flag).

---

## APS Failure at Scania Trucks (OpenML 41138), prepared by Soummil Goel

**Script:** `prep/prepare_aps_failure.py` (dataset_id `aps_failure`)

- **Target:** `class == 'pos'` (failure of the air pressure system) -> 1; `neg` (failure of another component) -> 0. Prevalence 0.0181 (1,375 of 76,000).
- **Missing values:**
  - UCI codes missing as `na`; OpenML has already turned it into NaN. 8.3% of all cells are missing, spread over 169 of 170 columns.
  - Columns dropped (>30% missing in the pool): `br_000` 82.13%, `bq_000` 81.24%, `bp_000` 79.60%, `bo_000` 77.33%, `cr_000` 77.26%, `ab_000` 77.26%, `bn_000` 73.38%, `bm_000` 66.07%, `bl_000` 45.44%, `bk_000` 38.34%.
  - All remaining missing values filled with the pool median: 548,597 cells in 159 columns. Rows dropped: 0.
- **Categoricals:** none - all 170 features are numeric (anonymised sensor counters and histogram bins).
- **Zero-variance columns:** `cd_000` is constant, so it is dropped.
- **Final:** 76,000 rows, 159 features, prevalence 0.0181, seed 42. Pool 53,200 / test 22,800, both at prevalence 0.0181.
- **Smallest feasible n_sub:** 500 (round(200 x 0.0181) = 4 positives is below 5).
- **Caveats:**
  - OpenML ships 170 predictors; the register lists 159 (which happens to be the final count after cleaning).
  - OpenML 41138 joins the UCI training (60,000) and test (16,000) files; our own 70/30 split replaces the original one.
  - Missingness depends on the class: a positive row has 17.3% of its cells missing on average, a negative row 8.2%. Median imputation removes that signal (no missing-value indicators are added), so models here see less than a researcher who kept the indicators would.
  - Features are heavy-tailed counters. They are standardised as-is, with no log transform, to stay consistent with the other datasets.

---

## MiniBooNE (OpenML 41150), prepared by Sheikh Mohsin

**Script:** `prep/prepare_miniboone.py` (dataset_id `miniboone`)

- **Target:** `signal == True` (electron neutrino) -> 1; `False` (muon neutrino background) -> 0. Shipped prevalence 0.2806 (36,499 of 130,064), matching the register.
- **Empty rows removed before the split:** 468 events have the placeholder `-999` in all 50 features (457 negatives, 11 positives). They carry no measurement at all, and imputing them would create 468 identical fake events (they are the dataset's 467 duplicate rows). They are removed **before** the split, so the split indices refer to the cleaned file and no row is dropped afterwards. The script asserts that no partial `-999` values remain.
- **Missing values:** none after the empty rows are removed.
- **Categoricals:** none - all 50 features are numeric particle-ID measurements.
- **Zero-variance columns:** none.
- **Final:** 129,596 rows, 50 features, prevalence 0.2816, seed 42. Pool 90,717 / test 38,879, prevalence 0.2816 / 0.2815.
- **Smallest feasible n_sub:** 50.
- **Caveat:** this is the only dataset where rows are removed; `n_shipped` and `n_dropped_empty_rows` are recorded in `miniboone_split.json`.

---

## Nomao (OpenML 1486), prepared by Priyansha Arora

**Script:** `prep/prepare_nomao.py` (dataset_id `nomao`)

- **Target:** register rule, `Class == '1'` (the two place records do **not** match) -> 1; `'2'` (they match) -> 0. Prevalence 0.2856 (9,844 of 34,465).
- **Missing values:** UCI codes missing as `?`; this OpenML copy has none. The generic `?` -> NaN rule is kept in the script. No columns dropped, no cells imputed, rows dropped: 0.
- **Categoricals:** the 29 categorical columns are the per-field comparison flags of the record pair (2 levels for `V7`, `V8`; 3 levels for the other 27). One-hot encoded with `drop_first=True` -> 56 dummy columns.
- **Zero-variance columns:** none.
- **Final:** 34,465 rows, 145 features (89 numeric + 56 dummies), prevalence 0.2856, seed 42. Pool 24,125 / test 10,340, both at prevalence 0.2856.
- **Smallest feasible n_sub:** 50.
- **Caveat:** 2,405 rows (7.0%) duplicate another row's features. They are kept, consistent with the register's convention that rows are the shipped count, but a duplicate can fall in both the pool and the test set.

---

## Higgs (OpenML 42769), prepared by Tejas Bhardwaj

**Script:** `prep/prepare_higgs.py` (dataset_id `higgs`)

- **Target:** register rule, `target == '0'` (background) -> 1; `'1'` (signal) -> 0. Prevalence 0.4701 (470,080 of 1,000,000), the 47.0% the Week 3 brief lists. Swapping which class is positive leaves every classifier's AUC unchanged, so the choice does not affect any comparison.
- **Missing values:** none.
- **Categoricals:** none - 21 low-level kinematic features and 7 high-level derived features, all numeric.
- **Zero-variance columns:** none.
- **Final:** 1,000,000 rows, 28 features, prevalence 0.4701, seed 42. Pool 700,000 / test 300,000, both at prevalence 0.4701.
- **Smallest feasible n_sub:** 50.
- **Caveats:**
  - This is the 1M-row OpenML version, not the full 11M-row UCI file.
  - 2,277 duplicate feature rows, kept as shipped.
  - The test set is 300,000 rows, so Component B scores truth on its fixed 10,000-row stratified subset (Week 3 rule).
