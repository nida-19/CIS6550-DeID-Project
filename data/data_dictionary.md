# Data dictionary

## Source
`data/raw/adult.data` is the UCI Adult (Census Income) training file (Becker & Kohavi, 1996), downloaded from
https://archive.ics.uci.edu/ml/machine-learning-databases/adult/ (SHA-256 `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`).
It has 32,561 rows; 30,162 remain after dropping rows with missing values (`?`). `adult.names` describes the original fields.

## Column roles
| Column | Role | Values (original) | Release B | Release C |
|---|---|---|---|---|
| age | quasi-identifier | 17-90 (72 values) | 10-year band (`<20`, `20-29` ... `90+`) | 20-year band (`17-29`, `30-49`, `50-69`, `70+`) |
| sex | quasi-identifier | Male / Female | exact | exact |
| race | quasi-identifier | 5 groups | exact | White / Non-white |
| marital_status | quasi-identifier | 7 groups | Married / Never-married / Previously-married | Married / Not-married |
| native_country | quasi-identifier (location) | 41 countries | 5 regions | United-States / Non-US |
| education | payload | 16 levels | exact | exact |
| workclass | payload | 7 groups | exact | exact |
| hours_per_week | payload | 1-99 | exact | exact |
| income | sensitive | <=50K / >50K | exact | exact |
| occupation | sensitive | 14 groups | exact | exact |
| fnlwgt, record_id | identifier-like | - | removed | removed |

## Files
`data/generated/` holds the public outputs (what an attacker or analyst would see):

| File | Contents |
|---|---|
| directory.csv | Simulated attacker directory: 2,000 people with fictional `person_name` plus their true age, sex, race, marital_status and native_country |
| release_A_names_removed.csv | All 30,162 records; identifiers removed; QIs exact; rows shuffled |
| release_B_k3.csv | Hierarchy B + suppression of classes < 3 (29,956 rows) |
| release_C_k3.csv | Hierarchy C + suppression of classes < 3 (30,157 rows) |
| release_{B,C}_k3_l2_income.csv | As above, also distinct 2-diverse on income |
| release_{B,C}_k3_l3_occupation.csv | As above, also distinct 3-diverse on occupation |
| dp_histogram_eps{0.1,1.0}.csv | Laplace-noised counts by 20-year age band x sex x income (noisy counts only) |

`data/keys/` holds the **evaluation keys**. They are never given to the attacker; they are used only to score the attacks.

| File | Contents |
|---|---|
| directory_key.csv | person_name -> record_id (row of the cleaned source) |
| release_*_key.csv | release_row (0-based row in the matching release file) -> record_id |

`record_id` is the 0-based row number of the cleaned dataset (`load_adult()` in `src/deid.py`).
