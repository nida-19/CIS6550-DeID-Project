# Is Removing Names Enough? Linkage Attacks, k-Anonymity, l-Diversity and Differential Privacy on Real Census Microdata

CIS\*6550 Privacy, Compliance and Human Aspects of Cybersecurity, University of Guelph. Final project, supporting materials.
Team: Komal Singh Ravindranath, Nida Sayed, Diya Noushad (equal share each). Instructor: Dr. Rozita Dara.

This folder contains everything needed to understand, review and reproduce the results in the technical report
(`report/Technical_Report.pdf`): the source code, the raw data, every generated dataset, every table and figure,
and the tests.

## 1. What the project does

We take a real public dataset (UCI Adult, 30,162 census records) and ask how well common de-identification techniques
protect the people in it.

1. **Linkage attack.** An attacker holds a directory of 2,000 named people with five quasi-identifiers (age, sex, race,
   marital status, country of birth) and matches it against a release with names removed (release A).
2. **Generalization and suppression (k-anonymity, k = 3).** Two hierarchies, moderate (B) and broad (C). The attack is repeated.
3. **Homogeneity attack and l-diversity.** Shows that k-anonymous groups can still reveal income, and fixes it.
4. **Utility.** Records retained, information loss (NCP, discernibility), analytic error and who is suppressed.
5. **Differential privacy.** Laplace noise on counts, showing sensitivity, parallel composition, sequential composition
   and post-processing, and a **differencing attack** that is perfect on exact counts and defeated by noise.

## 2. Folder contents

| File / folder | What it is |
|---|---|
| `README.md`, `README.pdf` | this file (the PDF has the same content, for easy reading) |
| `requirements.txt` | Python packages |
| `deidentification_experiment.ipynb` | main notebook, already executed (all outputs visible without running it) |
| `build_notebook.py` | regenerates the notebook from its source cells (optional) |
| `src/deid.py` | all algorithms: generalization, suppression, attacks, l-diversity, DP, metrics |
| `tests/test_deid.py` | 9 unit tests on a 10-record dataset whose answers were worked out by hand |
| `data/raw/` | original UCI Adult files (unchanged) |
| `data/generated/` | generated datasets: attacker directory, releases A/B/C, l-diverse releases, DP histograms |
| `data/keys/` | evaluation keys, used only to score the attacks (never given to the attacker) |
| `data/data_dictionary.md` | column roles, generalization hierarchies, and a description of every data file |
| `results/` | every table and number in the report, as CSV (plus `summary.json`) |
| `figures/` | every figure in the report, as PNG |
| `report/` | the technical report (`Technical_Report.pdf`, 15 pages) |

## 3. How to reproduce

### Option 1: Google Colab (nothing to install)

1. Go to https://colab.research.google.com, choose **File > Upload notebook**, and upload `deidentification_experiment.ipynb`.
2. Click the folder icon on the left, then the upload icon, and upload the project zip (`Final_Project_Deliverables.zip`).
   Wait until it appears in the file list.
3. Click the first code cell, press **Ctrl+M, A** to add a cell above it, and paste:

```python
import os, sys, zipfile, glob
for z in glob.glob("/content/*.zip"): zipfile.ZipFile(z).extractall("/content")
project = os.path.dirname(os.path.dirname(glob.glob("/content/**/src/deid.py", recursive=True)[0]))
os.chdir(project); sys.path.insert(0, os.path.join(project, "src"))
print("Ready:", os.getcwd())
```

4. Choose **Runtime > Run all**. Colab is slower than a laptop: expect roughly 5 to 15 minutes.
   Section 11 of the notebook prints the 19 validation checks, which should all be `True`.

### Option 2: your own computer (Windows, macOS or Linux; Python 3.10 or newer)

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q tests
```

```bash
jupyter nbconvert --to notebook --execute --inplace deidentification_experiment.ipynb --ExecutePreprocessor.timeout=1200
```

The tests take under a second (expected output: `9 passed`). The notebook takes about 2 minutes on a laptop and
rewrites `data/generated/`, `data/keys/`, `results/` and `figures/`. You can also open the notebook in Jupyter and
choose **Run All**. `python build_notebook.py` rebuilds the notebook from source; you do not need it, because the
notebook is already built.

### Check that you reproduced our files

All randomness is seeded (`SEED = 6550`). After running the notebook, print a fingerprint (the first 12 characters of
the SHA-256 hash) of the key output files. Run this from the project folder (in Colab, put it in a new cell at the end):

```python
import hashlib
for f in ["data/generated/directory.csv", "data/generated/release_A_names_removed.csv",
          "data/generated/release_B_k3.csv", "data/generated/release_C_k3.csv",
          "results/table_linkage.csv", "results/table_differencing_attack.csv"]:
    print(f, hashlib.sha256(open(f, "rb").read()).hexdigest()[:12])
```

Expected values:

| File | Fingerprint |
|---|---|
| `data/generated/directory.csv` | `4f82d465f468` |
| `data/generated/release_A_names_removed.csv` | `d1c428cde805` |
| `data/generated/release_B_k3.csv` | `97ab52e56f50` |
| `data/generated/release_C_k3.csv` | `af96bab75b42` |
| `results/table_linkage.csv` | `2009345df12f` |
| `results/table_differencing_attack.csv` | `68a76dc3b884` |

If a fingerprint differs but the numbers in the `results/` tables match, the difference comes from library versions
(for example how a number is formatted), not from the experiment.

## 4. Verification status

* **Unit tests:** 9 of 9 pass (`tests/test_deid.py`). They cover: age bands nest; generalization; equivalence classes and
  suppression; linkage outcomes; l-diversity; Laplace noise scale; DP histogram post-processing; the exact differencing
  attack; the DP bound and TVD.
* **Notebook checks:** 19 of 19 pass (section 11), including: no identifier, record id or sampling weight in any public
  file; k-anonymity verified independently; released + suppressed = 30,162; release rows are shuffled; linkage outcomes
  partition the directory; unique matches in release A equal the number of targets unique in the population; Laplace
  variance within 2% of 2/ε²; l-diverse releases really are l-diverse; DP histogram cells are disjoint and cover everyone.
* **Robustness:** the linkage attack is repeated with 10 independently sampled directories (`results/table_linkage_robustness.csv`).
* **Clean re-run:** we unzipped this package into an empty folder, followed section 3 exactly, and every
  regenerated file in `data/generated/`, `data/keys/`, `results/` and `figures/` (42 files) was byte-for-byte identical
  to the submitted version. The notebook also runs in Google Colab.
* Figures can differ slightly between machines because of font rendering; the data and tables do not.

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'deid'` or `FileNotFoundError: data/raw/...` | The notebook is not running inside the project folder. In Colab, run the setup cell from section 3 first; locally, start Jupyter from the project folder. |
| `NameError: name ... is not defined` | Cells ran out of order. Choose **Runtime > Restart session**, then **Run all**. |
| `AssertionError` in a validation check | A setting (`SEED`, `K`, `N_TARGETS`) or the data was changed. Restore the originals. |
| `ModuleNotFoundError: nbformat` | Only needed for `build_notebook.py`; the notebook is already built. |
| Colab run seems stuck | It is slow, not stuck: sections 9 and 10 run 1,000 and 200 repetitions. Wait for it to finish. |

## 6. Where each table and figure in the report comes from

| Report | File | Notebook section |
|---|---|---|
| Table 1, Table 2 (attribute roles, hierarchies) | `data/data_dictionary.md` | 1, 4 |
| Figure 1 (class sizes) | `figures/fig1_class_sizes.png`, `results/table_equivalence_classes.csv` | 4 |
| Table 3 (linkage attack and 10-seed check) | `results/table_linkage.csv`, `results/table_linkage_robustness.csv`, `results/linkage_detail_*.csv` | 5 |
| Who is at risk (Section 3.1) | `results/table_uniqueness_by_group.csv` | 5 |
| Figure 2 (linkage outcomes) | `figures/fig2_linkage_outcomes.png` | 5 |
| Table 4 (homogeneity attack) | `results/table_homogeneity.csv`, `results/example_homogeneous_class_B.csv` | 6 |
| Table 5 (l-diversity) | `results/table_l_diversity.csv` | 6 |
| Figure 3 (k sweep) | `figures/fig3_k_sweep.png`, `results/table_k_sweep.csv` | 7 |
| Figure 4 (attacker knowledge) | `figures/fig4_attacker_knowledge.png`, `results/table_attacker_knowledge.csv` | 7 |
| Table 6 (utility) | `results/table_utility.csv` | 8 |
| Table 7 (who is suppressed) | `results/table_suppression_bias.csv` | 8 |
| Figure 5 (DP accuracy) | `figures/fig5_dp_utility.png`, `results/table_dp_utility.csv` | 9 |
| Table 8 (differencing attack) | `results/table_differencing_attack.csv` | 10 |
| Figure 6 (attack vs ε, repeated queries) | `figures/fig6_differencing_attack.png`, `results/table_repeated_queries.csv` | 10 |
| Headline numbers | `results/summary.json` | 12 |

## 7. Key results

| | Release A (names removed) | Release B (k = 3) | Release C (k = 3) |
|---|---|---|---|
| Directory targets uniquely re-identified | 7.2% | 0% | 0% |
| Expected re-identification (random guess among matches) | 11.5% | 0.90% | 0.18% |
| Targets whose income is still disclosed (homogeneity) | 25.5% | 4.65% | 0.20% |
| Records retained | 100% | 99.3% | 99.98% |
| Normalized certainty penalty | 0 | 0.074 | 0.169 |

* **l-diversity closes the homogeneity leak:** enforcing 2-diverse income on release B reduces income disclosure from
  4.65% to 0%, at the cost of 1,500 additional suppressed records (94.3% retained).
* **Who is at risk** in release A (unique on the five quasi-identifiers): non-White 24.2% vs White 4.1%; born outside the
  US 60.5% vs born in the US 1.7%.
* **Differencing attack** on a counting interface: 100% balanced accuracy on exact counts; 51% (a coin flip) at
  ε = 0.1 per query; 62% at ε = 1.

## 8. Data source and ethics

* **Source:** UCI Adult (Census Income) dataset, Becker, B., & Kohavi, R. (1996), UCI Machine Learning Repository,
  https://doi.org/10.24432/C5XW20, licensed CC BY 4.0. We use the training file `adult.data`
  (SHA-256 `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`). `adult.test` and `adult.names` are
  included unchanged; `adult.test` is not used.
* **Cleaning:** 32,561 rows; the 2,399 rows with a missing value (`?`) are dropped, leaving 30,162.
* **Generated datasets** (`data/generated/`): the attacker directory; release A (names removed); releases B and C
  (k = 3); their l-diverse versions (l = 2 on income, l = 3 on occupation); and two DP histograms (ε = 0.1 and ε = 1).
  Every file is described in `data/data_dictionary.md`.
* **Ethics:** the names in `directory.csv` are fictional, and no real personal information is collected or used.
  `data/keys/` links released rows to the true records; it exists only to score the attacks and would never be
  published in a real release.

## 9. Software

Tested with Python 3.13, NumPy 2.5, pandas 3.0, Matplotlib 3.11, nbconvert 7.18 and pytest 9.1. The minimum versions are in
`requirements.txt`. The software used is cited in the report's references.
