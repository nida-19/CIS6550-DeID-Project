"""Builds deidentification_experiment.ipynb from the cells below.

Run:  python build_notebook.py && jupyter nbconvert --to notebook --execute --inplace deidentification_experiment.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# De-identification of Census Microdata: Linkage Attacks, k-Anonymity, l-Diversity and Differential Privacy
**CIS\*6550 Final Project** - Komal Singh Ravindranath, Nida Sayed, Diya Noushad

**Research question.** How do generalization and suppression (k-anonymity) change the chance that records can be linked
back to individuals, how much useful detail is lost, and what does differential privacy (Laplace output perturbation)
offer against attacks that k-anonymity cannot stop?

**Dataset.** UCI Adult / Census Income (Becker & Kohavi, 1996), training split, 32,561 real records extracted from the
1994 US Census. It contains no names, so the *attacker directory* (with fictional names) is simulated from it.

Sections
1. Setup and data
2. Attacker model and directory
3. Release A - names removed (baseline linkage attack)
4. Releases B and C - generalization + suppression (k = 3)
5. Linkage results and robustness across seeds
6. Homogeneity attack and l-diversity
7. Sensitivity to k and to attacker knowledge
8. Utility / information loss
9. Differential privacy: Laplace mechanism, composition, post-processing
10. Differencing attack: exact vs. noisy counts
11. Validation checks
12. Save all generated datasets, tables and figures
""")

code(r"""
import sys, os, json, hashlib
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from deid import *

SEED = 6550
N_TARGETS = 2000
K = 3
os.makedirs("data/generated", exist_ok=True)
os.makedirs("data/keys", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# Chart style: validated categorical slots (blue, orange, aqua), thin marks, recessive grid
C1, C2, C3, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
pd.set_option("display.width", 140)
def save(fig, name):
    fig.tight_layout(); fig.savefig(f"figures/{name}.png", bbox_inches="tight"); plt.show()
""")

md("## 1. Setup and data")
code(r"""
RAW = "data/raw/adult.data"
print("SHA-256 of raw file:", hashlib.sha256(open(RAW, "rb").read()).hexdigest())
df = load_adult(RAW)
print(f"{len(df):,} complete records after removing rows with missing values (from 32,561)")
df.head()
""")
code(r"""
overview = pd.DataFrame({
    "role": ["quasi-identifier"] * len(QI) + ["payload"] * len(PAYLOAD) + ["sensitive"] * len(SENSITIVE),
    "distinct values": [df[c].nunique() for c in QI + PAYLOAD + SENSITIVE],
}, index=QI + PAYLOAD + SENSITIVE)
overview
""")

md(r"""
## 2. Attacker model and directory
* The attacker holds a **directory** (think voter list or people-search site) with each target's *name, age, sex, race,
  marital status and country of origin*, and knows each target is in the released table (worst case assumed by the proposal).
* The attacker sees only the directory and the released table. Identifiers, the source `record_id` and row order are not
  released (rows are shuffled). A separate **evaluation key**, never given to the attacker, records which row is whom.
* The generalization scheme is public (Kerckhoffs' principle), so the attacker can generalize directory values the same way.
""")
code(r"""
rng_dir = np.random.default_rng(SEED)
directory, directory_key = build_directory(df, N_TARGETS, rng_dir)
directory.head()
""")

md(r"""
## 3. Release A - names removed (baseline)
Only direct identifiers are dropped. `fnlwgt` is also dropped: it is a census sampling weight with 20,263 distinct values,
so it would act as a near-unique identifier.
""")
code(r"""
rng_rel = np.random.default_rng(SEED + 1)
releases = {}
for name, k in [("A", None), ("B", K), ("C", K)]:
    rel, key, sup = make_release(df, LEVELS[name], k, rng_rel)
    releases[name] = dict(release=rel, key=key, suppressed=sup, k=k)
releases["A"]["release"].head()
""")

md(r"""
## 4. Releases B and C - generalization + suppression (k = 3)

| QI | A (names removed) | B (moderate) | C (broad) |
|---|---|---|---|
| age | exact year | 10-year band | 20-year band |
| sex | exact | exact | exact |
| race | 5 groups | 5 groups | White / Non-white |
| marital status | 7 groups | Married / Never / Previously married | Married / Not married |
| country (location) | 41 countries | 5 regions | US / Non-US |
| suppression | none | classes with < 3 records | classes with < 3 records |

Postal code is not available in Adult, so **country of origin stands in for location**, generalized via a region hierarchy.
""")
code(r"""
rows = []
for name in "ABC":
    g = generalize(df, LEVELS[name])
    cs_before = class_sizes(g)
    rel = releases[name]["release"]
    cs_after = class_sizes(rel)
    rows.append({
        "release": name,
        "equivalence classes (before suppression)": g.groupby(QI).ngroups,
        "records in classes of size 1": int((cs_before == 1).sum()),
        "records in classes < k": int((cs_before < K).sum()),
        "records suppressed": len(releases[name]["suppressed"]),
        "records released": len(rel),
        "min class size (after)": int(cs_after.min()),
        "median class size (after)": float(cs_after.median()),
        f"is {K}-anonymous": is_k_anonymous(rel, K),
    })
class_table = pd.DataFrame(rows).set_index("release")
class_table.to_csv("results/table_equivalence_classes.csv")
class_table.T
""")
code(r"""
fig, ax = plt.subplots(figsize=(7.2, 3.6))
bins = [1, 2, 3, 5, 10, 25, 50, 100, 250, 1000, 5000, 20000]
labels = ["1", "2", "3-4", "5-9", "10-24", "25-49", "50-99", "100-249", "250-999", "1k-5k", "5k+"]
x = np.arange(len(labels)); w = 0.27
for i, (name, col) in enumerate(zip("ABC", [C1, C2, C3])):
    cs = class_sizes(generalize(df, LEVELS[name]))
    share = pd.cut(cs, bins=bins, right=False, labels=labels).value_counts(sort=False) / len(df) * 100
    ax.bar(x + (i - 1) * w, share.values, w * 0.92, color=col, label=f"Release {name}")
ax.axvline(1.5, color=INK2, lw=1, ls="--"); ax.text(1.55, ax.get_ylim()[1] * 0.92, "k = 3 threshold:\nleft of line is suppressed", color=INK2, fontsize=8)
ax.set_xticks(x, labels, rotation=0, fontsize=8)
ax.set_xlabel("Size of the record's equivalence class (records sharing all QI values)")
ax.set_ylabel("% of all 30,162 records")
ax.set_title("Equivalence-class sizes before suppression, by release")
ax.legend(loc="upper left")
save(fig, "fig1_class_sizes")
""")

md("## 5. Linkage attack results")
code(r"""
link_rows, link_results = [], {}
for name in "ABC":
    r = releases[name]
    res = linkage_attack(r["release"], r["key"], directory, directory_key, LEVELS[name])
    link_results[name] = res
    link_rows.append({"release": name, **summarize_linkage(res)})
linkage_table = pd.DataFrame(link_rows).set_index("release").round(2)
linkage_table.to_csv("results/table_linkage.csv")
linkage_table
""")
code(r"""
# Hand-checkable example: one uniquely linked target in release A and what the attacker learns
ex = link_results["A"].query("outcome == 'unique_correct'").iloc[0]
print("Directory entry:", directory.loc[directory.person_name == ex.person_name].to_dict("records")[0])
match = releases["A"]["release"]
m = match[(match[QI].astype(str) == pd.Series({c: str(directory.loc[directory.person_name == ex.person_name, c].iloc[0]) for c in QI})).all(axis=1)]
print("Matching released rows:", len(m)); print(m.to_dict("records")[0])
print("Evaluation key says record_id", ex.record_id, "-> true income:", df.loc[df.record_id == ex.record_id, "income"].iloc[0])
""")
code(r"""
# Robustness: repeat with 10 different directories (seeds)
rob = []
for s in range(10):
    d, dk = build_directory(df, N_TARGETS, np.random.default_rng(1000 + s))
    for name in "ABC":
        r = releases[name]
        sm = summarize_linkage(linkage_attack(r["release"], r["key"], d, dk, LEVELS[name]))
        rob.append({"seed": 1000 + s, "release": name, "unique_correct_pct": sm["unique_correct_pct"],
                    "expected_reid_pct": sm["expected_reid_pct"]})
rob = pd.DataFrame(rob)
robust = rob.groupby("release")[["unique_correct_pct", "expected_reid_pct"]].agg(["mean", "std", "min", "max"]).round(2)
robust.to_csv("results/table_linkage_robustness.csv")
robust
""")
code(r"""
# Who is at risk? Share of records that are unique on the 5 QIs (release A), by demographic group
pop_unique = class_sizes(df) == 1
groups = [("White", df.race == "White"), ("Non-White", df.race != "White"),
          ("Born in the US", df.native_country == "United-States"), ("Born outside the US", df.native_country != "United-States"),
          ("Under 65", df.age < 65), ("Aged 65+", df.age >= 65), ("All records", df.age > 0)]
risk_by_group = pd.DataFrame([{"group": g, "records": int(m.sum()), "unique %": round(100 * pop_unique[m].mean(), 1)}
                              for g, m in groups])
risk_by_group.to_csv("results/table_uniqueness_by_group.csv", index=False)
risk_by_group
""")
code(r"""
fig, ax = plt.subplots(figsize=(7.2, 3.2))
order = ["unique_correct", "ambiguous", "no_match"]
cols = {"unique_correct": C2, "ambiguous": C1, "no_match": GREY}
nice = {"unique_correct": "Uniquely re-identified", "ambiguous": "Ambiguous (2+ matches)", "no_match": "No match (suppressed)"}
left = np.zeros(3)
for o in order:
    vals = np.array([(link_results[n]["outcome"] == o).mean() * 100 for n in "ABC"])
    ax.barh(["A: names removed", "B: moderate, k=3", "C: broad, k=3"], vals, left=left, color=cols[o],
            edgecolor="white", linewidth=2, label=nice[o], height=0.55)
    for i, v in enumerate(vals):
        if v >= 3: ax.text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=9)
    left += vals
for i, n in enumerate("ABC"):
    ax.text(101, i, f"exp. re-id {linkage_table.loc[n, 'expected_reid_pct']:.2f}%", va="center", fontsize=8, color=INK2)
ax.invert_yaxis(); ax.set_xlim(0, 125); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel(f"% of {N_TARGETS:,} directory targets"); ax.grid(axis="y", visible=False)
ax.set_title("Linkage-attack outcome per release")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=3, fontsize=8)
save(fig, "fig2_linkage_outcomes")
""")

md(r"""
## 6. Homogeneity attack and l-diversity
k-anonymity hides *which* row is the target, but if every row in the target's equivalence class has the same sensitive
value, the attacker learns that value anyway (Machanavajjhala et al., 2007). We measure this for **income** (2 values) and
**occupation** (14 values), then enforce *distinct l-diversity* (l = 2 for income, l = 3 for occupation) by suppressing the
classes that fail.
""")
code(r"""
def attribute_disclosure(name, release, key, sensitive):
    # targets whose (generalized) class in the release is homogeneous in `sensitive`
    res = linkage_attack(release, key, directory, directory_key, LEVELS[name])
    tab = diversity_table(release, sensitive)
    g = generalize(directory, LEVELS[name]).merge(tab, on=QI, how="left")
    disclosed = (g["distinct"] == 1).to_numpy()
    true_val = df.set_index("record_id").loc[directory_key.record_id, sensitive].to_numpy()
    learned = release.groupby(QI, observed=True)[sensitive].first().rename("learned").reset_index()
    g = g.merge(learned, on=QI, how="left")
    correct = disclosed & (g["learned"].to_numpy() == true_val)
    return disclosed.mean() * 100, correct.mean() * 100

hom_rows = []
for name in "ABC":
    rel, key = releases[name]["release"], releases[name]["key"]
    for sens, l in [("income", 2), ("occupation", 3)]:
        h = homogeneity_summary(rel, sens, l)
        disc, corr = attribute_disclosure(name, rel, key, sens)
        hom_rows.append({"release": name, "sensitive": sens, "classes": h["classes"],
                         "homogeneous classes": h["homogeneous_classes"],
                         "records in homogeneous classes %": round(h["records_in_homogeneous_pct"], 2),
                         f"records in classes below l %": round(h[f"records_in_classes_below_l{l}_pct"], 2),
                         "targets whose value is disclosed %": round(corr, 2)})
hom_table = pd.DataFrame(hom_rows)
hom_table.to_csv("results/table_homogeneity.csv", index=False)
hom_table
""")
code(r"""
# A concrete 3-anonymous but homogeneous class from release B (the k-anonymity limitation)
tabB = diversity_table(releases["B"]["release"], "income")
smallest_hom = tabB[(tabB.distinct == 1)].sort_values("size").iloc[0]
example_class = releases["B"]["release"].merge(pd.DataFrame([smallest_hom[QI]]), on=QI)
example_class.to_csv("results/example_homogeneous_class_B.csv", index=False)
example_class
""")
code(r"""
ldiv_rows, ldiv_releases = [], {}
for name in "BC":
    rel, key = releases[name]["release"], releases[name]["key"]
    for sens, l in [("income", 2), ("occupation", 3)]:
        r2, k2 = enforce_l_diversity(rel, key, sens, l)
        ldiv_releases[(name, sens, l)] = (r2, k2)
        disc, corr = attribute_disclosure(name, r2, k2, sens)
        ldiv_rows.append({"release": f"{name} + {l}-diverse {sens}", "records released": len(r2),
                          "extra records suppressed": len(rel) - len(r2),
                          "total retained %": round(100 * len(r2) / len(df), 2),
                          "still k-anonymous": is_k_anonymous(r2, K),
                          "targets whose value is disclosed %": round(corr, 2)})
ldiv_table = pd.DataFrame(ldiv_rows).set_index("release")
ldiv_table.to_csv("results/table_l_diversity.csv")
ldiv_table
""")

md("## 7. Sensitivity analysis: the choice of k and the attacker's knowledge")
code(r"""
ks = [1, 2, 3, 5, 10, 25, 50, 100]
sweep = []
for name in "BC":
    for k in ks:
        rel, key, sup = make_release(df, LEVELS[name], k, np.random.default_rng(SEED + 10))
        sm = summarize_linkage(linkage_attack(rel, key, directory, directory_key, LEVELS[name]))
        h = homogeneity_summary(rel, "income", 2)
        sweep.append({"hierarchy": name, "k": k, "suppressed %": 100 * len(sup) / len(df),
                      "unique re-id %": sm["unique_correct_pct"], "expected re-id %": sm["expected_reid_pct"],
                      "income-homogeneous records %": h["records_in_homogeneous_pct"]})
sweep = pd.DataFrame(sweep).round(3)
sweep.to_csv("results/table_k_sweep.csv", index=False)
sweep
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
for name, col in zip("BC", [C2, C3]):
    s = sweep[sweep.hierarchy == name]
    axes[0].plot(s.k, s["suppressed %"], marker="o", ms=5, lw=2, color=col, label=f"Hierarchy {name}")
    axes[1].plot(s.k, s["expected re-id %"], marker="o", ms=5, lw=2, color=col, label=f"Hierarchy {name}")
for a in axes: a.set_xscale("log"); a.set_xticks(ks, [str(k) for k in ks]); a.set_xlabel("k (minimum class size)")
axes[0].set_ylabel("% of records suppressed"); axes[0].set_title("Cost: suppression")
axes[1].set_ylabel("% of targets (expected)"); axes[1].set_title("Risk: expected re-identification")
axes[0].legend()
save(fig, "fig3_k_sweep")
""")
code(r"""
# How much does the attacker need to know? Population uniqueness in the un-generalized data
knowledge = [["age", "sex"], ["age", "sex", "native_country"], ["age", "sex", "race", "native_country"],
             QI, QI + ["education"], QI + ["education", "workclass"]]
kn = []
for q in knowledge:
    cs = class_sizes(df, q)
    kn.append({"attacker knows": " + ".join(q), "#QIs": len(q), "unique records %": round(100 * (cs == 1).mean(), 2),
               "records in classes < 3 %": round(100 * (cs < 3).mean(), 2)})
kn = pd.DataFrame(kn)
kn.to_csv("results/table_attacker_knowledge.csv", index=False)
kn
""")
code(r"""
fig, ax = plt.subplots(figsize=(7.2, 2.9))
lab = ["age, sex", "+ country", "+ race", "+ marital\n(our QI set)", "+ education", "+ workclass"]
ax.bar(lab, kn["unique records %"], color=C1, width=0.55)
for i, v in enumerate(kn["unique records %"]): ax.text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
ax.set_ylabel("% of records unique"); ax.grid(axis="x", visible=False)
ax.set_title("Unique records in un-generalized data as attacker knowledge grows")
save(fig, "fig4_attacker_knowledge")
""")

md(r"""
## 8. Utility and information loss
* **Retained %** - share of the 30,162 records released.
* **NCP** - Normalized Certainty Penalty (Xu et al., 2006): 0 = exact values, 1 = fully generalized.
* **Discernibility** (Bayardo & Agrawal, 2005): sum of squared class sizes + N per suppressed record (lower = more detail).
* **Analytic error** - absolute error in the share earning >50K for each of 8 cells (20-year age band x sex), versus the original.
* **Occupation TVD** - total variation distance between the occupation distribution released and the original.
""")
code(r"""
truth_rate = income_rate_table(df)
util_rows = []
for name in "ABC":
    rel = releases[name]["release"]; cs = class_sizes(rel)
    err = (income_rate_table(rel) - truth_rate).abs()
    util_rows.append({"release": name, "retained %": 100 * len(rel) / len(df), "NCP": ncp(LEVELS[name], df),
                      "discernibility (millions)": discernibility(len(rel), cs, len(releases[name]["suppressed"]), len(df)) / 1e6,
                      "avg class size": cs.mean(),
                      "income-rate MAE (pct points)": 100 * err.mean(), "income-rate max err (pp)": 100 * err.max(),
                      "occupation TVD": tvd(rel.occupation.value_counts(), df.occupation.value_counts())})
for (name, sens, l), (r2, k2) in ldiv_releases.items():
    cs = class_sizes(r2); err = (income_rate_table(r2) - truth_rate).abs()
    util_rows.append({"release": f"{name} + {l}-div {sens}", "retained %": 100 * len(r2) / len(df), "NCP": ncp(LEVELS[name], df),
                      "discernibility (millions)": discernibility(len(r2), cs, len(df) - len(r2), len(df)) / 1e6,
                      "avg class size": cs.mean(),
                      "income-rate MAE (pct points)": 100 * err.mean(), "income-rate max err (pp)": 100 * err.max(),
                      "occupation TVD": tvd(r2.occupation.value_counts(), df.occupation.value_counts())})
util_table = pd.DataFrame(util_rows).set_index("release").round(4)
util_table.to_csv("results/table_utility.csv")
util_table
""")
code(r"""
# Who is suppressed? Compare the suppressed records with the whole dataset
bias_rows = []
for name in "BC":
    s = df[df.record_id.isin(releases[name]["suppressed"])]
    for label, mask in [("born outside the US", lambda d: d.native_country != "United-States"),
                        ("non-White", lambda d: d.race != "White"), ("aged 70+", lambda d: d.age >= 70),
                        ("earning >50K", lambda d: d.income == ">50K")]:
        bias_rows.append({"release": name, "group": label, "% of all records": 100 * mask(df).mean(),
                          "% of suppressed records": 100 * mask(s).mean() if len(s) else np.nan, "n suppressed": len(s)})
bias_table = pd.DataFrame(bias_rows).round(1)
bias_table.to_csv("results/table_suppression_bias.csv", index=False)
bias_table
""")
code(r"""
# What analyses become impossible? Example: income rate by exact age is only possible in release A
print("Distinct age values: A =", releases["A"]["release"].age.nunique(), " B =", releases["B"]["release"].age.nunique(),
      " C =", releases["C"]["release"].age.nunique())
print("Distinct countries/regions: A =", releases["A"]["release"].native_country.nunique(),
      " B =", releases["B"]["release"].native_country.nunique(), " C =", releases["C"]["release"].native_country.nunique())
""")

md(r"""
## 9. Differential privacy: Laplace output perturbation
Instead of releasing records, a curator answers **counting queries** with noise drawn from Laplace(0, Δ/ε).
Principles demonstrated:
1. **Sensitivity and the Laplace mechanism** - a count changes by at most Δ = 1 when one person is added or removed, so
   Laplace(1/ε) noise gives ε-DP (Dwork et al., 2006).
2. **Parallel composition** - the cells of a histogram are disjoint, so the whole table costs ε, not ε × #cells.
3. **Sequential composition / privacy budget** - asking overlapping queries adds up: m queries at ε each cost mε.
4. **Post-processing immunity** - rounding, clipping at 0 and computing rates from noisy counts cannot weaken the guarantee.

Query released: number of people in each (20-year age band × sex × income) cell - 16 disjoint cells.
""")
code(r"""
rng_dp = np.random.default_rng(SEED + 2)
df_q = df.assign(age20=age_band(df.age, 20))
by = ["age20", "sex", "income"]
EPS = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
TRIALS = 1000
true_tab = df_q.groupby(by).size()
dp_rows = []
for eps in EPS:
    cnt_err, rate_err = [], []
    for _ in range(TRIALS):
        h = dp_histogram(df_q, by, eps, rng_dp).set_index(by)
        cnt_err.append((h.noisy_count - h.true_count).abs().mean())
        noisy = h.noisy_count.unstack("income")
        rate = (noisy[">50K"] / (noisy[">50K"] + noisy["<=50K"]).replace(0, np.nan)).fillna(0)  # post-processing
        rate_err.append((rate - truth_rate.reindex(rate.index)).abs().mean() * 100)
    dp_rows.append({"epsilon": eps, "noise scale b = 1/eps": 1 / eps, "count MAE": np.mean(cnt_err),
                    "theoretical count MAE (= b, before rounding)": 1 / eps,
                    "income-rate MAE (pp)": np.mean(rate_err), "rate MAE 95th pct (pp)": np.percentile(rate_err, 95)})
dp_table = pd.DataFrame(dp_rows).round(4)
dp_table.to_csv("results/table_dp_utility.csv", index=False)
dp_table
""")
code(r"""
# Save one example DP release at eps = 0.1 and eps = 1 (the "generated datasets" for the DP part)
for eps in [0.1, 1.0]:
    h = dp_histogram(df_q, by, eps, np.random.default_rng(SEED + 3))
    h[by + ["noisy_count"]].to_csv(f"data/generated/dp_histogram_eps{eps}.csv", index=False)
    print(f"eps={eps}"); display(h.head(8))
""")
code(r"""
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.plot(dp_table.epsilon, dp_table["income-rate MAE (pp)"], marker="o", ms=5, lw=2, color=C1, label="DP histogram (Laplace)")
for name, col, ls in [("B", C2, "--"), ("C", C3, ":")]:
    v = util_table.loc[name, "income-rate MAE (pct points)"]
    ax.axhline(v, color=col, lw=2, ls=ls); ax.text(0.0105, v * 1.12, f"k=3 release {name} (microdata): {v:.2f} pp", va="bottom", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(EPS, [str(e) for e in EPS])
ax.set_xlabel("ε per query (smaller = more private)"); ax.set_ylabel("Mean abs. error, pct points")
ax.set_title("Error in the '>50K share by age band x sex' table")
ax.set_xlim(0.008, 8)
ax.legend(loc="upper right")
save(fig, "fig5_dp_utility")
""")

md(r"""
## 10. Differencing attack: exact vs. noisy counts
The attacker asks two aggregate queries that differ only by the target:
* Q1 = COUNT(income > 50K)
* Q2 = COUNT(income > 50K AND (age, sex, race, marital, country) ≠ target's values)

For a target who is unique on those QIs, Q1 − Q2 is exactly the target's income bit. Targets are the directory entries that
are unique in the data. The guess is ">50K" if the estimated difference is above 0.5. We report **balanced accuracy**
(mean of the true-positive and true-negative rates: 50% = coin flip) and compare with the DP upper bound e^ε/(1+e^ε) for the
total budget spent (2 queries → 2ε; with m repetitions each → 2mε).
""")
code(r"""
pop_cs = class_sizes(df)
unique_ids = set(df.loc[pop_cs == 1, "record_id"])
uniq_targets = directory[directory_key.record_id.isin(unique_ids).to_numpy()].reset_index(drop=True)
uniq_truth = df.set_index("record_id").loc[directory_key.record_id[directory_key.record_id.isin(unique_ids)], "income"].eq(">50K").to_numpy()
print(f"{len(uniq_targets)} of {N_TARGETS} directory targets are unique on the QIs; {uniq_truth.mean():.1%} of them earn >50K")

def bal_acc(guess, truth):
    tpr = (guess & truth).sum() / max(truth.sum(), 1); tnr = (~guess & ~truth).sum() / max((~truth).sum(), 1)
    return 50 * (tpr + tnr)

exact = differencing_attack(df, uniq_targets, None, rng_dp)
print("Exact counts: balanced accuracy =", bal_acc(exact.guess_hi.to_numpy(), uniq_truth), "%")

diff_rows = []
REPS = 200
for eps in EPS:
    accs = [bal_acc(differencing_attack(df, uniq_targets, eps, rng_dp).guess_hi.to_numpy(), uniq_truth) for _ in range(REPS)]
    diff_rows.append({"epsilon per query": eps, "total budget (2 queries)": 2 * eps,
                      "attack balanced accuracy %": np.mean(accs),
                      "DP bound %": 100 * best_balanced_accuracy(2 * eps)})
diff_table = pd.DataFrame(diff_rows).round(2)
diff_table.loc[len(diff_table)] = {"epsilon per query": np.inf, "total budget (2 queries)": np.inf,
                                   "attack balanced accuracy %": bal_acc(exact.guess_hi.to_numpy(), uniq_truth), "DP bound %": 100}
diff_table.to_csv("results/table_differencing_attack.csv", index=False)
diff_table
""")
code(r"""
# Sequential composition: the attacker repeats each query m times and averages (eps = 0.1 per answer)
rep_rows = []
for m in [1, 5, 10, 25, 50, 100, 250]:
    accs = [bal_acc(differencing_attack(df, uniq_targets, 0.1, rng_dp, repeats=m).guess_hi.to_numpy(), uniq_truth) for _ in range(50)]
    rep_rows.append({"repetitions m": m, "total budget 2*m*eps": 2 * m * 0.1, "attack balanced accuracy %": np.mean(accs),
                     "DP bound %": 100 * best_balanced_accuracy(2 * m * 0.1)})
rep_table = pd.DataFrame(rep_rows).round(2)
rep_table.to_csv("results/table_repeated_queries.csv", index=False)
rep_table
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
d = diff_table[np.isfinite(diff_table["epsilon per query"])]
axes[0].plot(d["epsilon per query"], d["attack balanced accuracy %"], marker="o", ms=5, lw=2, color=C2, label="Attack (measured)")
axes[0].plot(d["epsilon per query"], d["DP bound %"], lw=2, ls="--", color=GREY, label="DP upper bound")
axes[0].axhline(100, color=INK2, lw=1, ls=":"); axes[0].text(0.012, 96, "exact counts: 100%", fontsize=8, color=INK2)
axes[0].set_xscale("log"); axes[0].set_xticks(EPS, [str(e) for e in EPS], fontsize=8)
axes[0].set_xlabel("ε per query"); axes[0].set_ylabel("Balanced accuracy %"); axes[0].set_ylim(45, 102)
axes[0].set_title("One query pair, varying ε"); axes[0].legend(loc="center right", fontsize=8)
axes[1].plot(rep_table["repetitions m"], rep_table["attack balanced accuracy %"], marker="o", ms=5, lw=2, color=C2, label="Attack (measured)")
axes[1].plot(rep_table["repetitions m"], rep_table["DP bound %"], lw=2, ls="--", color=GREY, label="DP upper bound")
axes[1].set_xscale("log"); axes[1].set_xlabel("Repetitions m (ε = 0.1 each)"); axes[1].set_ylim(45, 102)
ms = rep_table["repetitions m"].tolist(); axes[1].set_xticks(ms, [str(m) for m in ms], fontsize=8); axes[1].minorticks_off()
axes[0].minorticks_off()
axes[1].set_title("Repeating queries spends budget")
save(fig, "fig6_differencing_attack")
""")

md("## 11. Validation checks")
code(r"""
checks = {}
# (a) no direct identifiers / record ids / sampling weight in any public file
for name in "ABC":
    cols = set(releases[name]["release"].columns)
    checks[f"release {name}: no identifier columns"] = not ({"record_id", "person_name", "fnlwgt"} & cols)
# (b) k-anonymity verified independently of make_release
for name in "BC":
    rel = releases[name]["release"]
    checks[f"release {name}: every QI combination occurs >= {K} times"] = int(rel.groupby(QI).size().min()) >= K
# (c) released + suppressed = original
for name in "ABC":
    r = releases[name]
    checks[f"release {name}: released + suppressed = {len(df)}"] = len(r["release"]) + len(r["suppressed"]) == len(df)
# (d) rows are shuffled (release order is not source order)
checks["release A: row order differs from source"] = not (releases["A"]["key"].record_id.to_numpy() == np.arange(len(df))).all()
# (e) linkage outcomes partition the directory
for name in "ABC":
    checks[f"release {name}: outcomes sum to {N_TARGETS}"] = link_results[name].outcome.value_counts().sum() == N_TARGETS
# (f) release A unique-correct count equals number of targets unique in the population
checks["release A: unique matches = targets with population class size 1"] = (
    (link_results["A"].outcome == "unique_correct").sum() == len(uniq_targets))
# (g) Laplace noise has the right spread: Var = 2 b^2
z = laplace_count(np.zeros(200000), 0.5, np.random.default_rng(1))
checks["Laplace(eps=0.5): empirical variance within 2% of 2/eps^2 = 8"] = abs(z.var() - 8) / 8 < 0.02
# (h) l-diverse releases really are l-diverse
for (name, sens, l), (r2, _) in ldiv_releases.items():
    checks[f"{name} + {l}-div {sens}: min distinct = {l}"] = int(r2.groupby(QI)[sens].nunique().min()) >= l
# (i) DP histogram cells are disjoint and cover everyone (parallel composition precondition)
checks["DP histogram: true cell counts sum to N"] = int(true_tab.sum()) == len(df)
pd.Series(checks, name="passed").to_frame()
""")
code(r"""
assert all(checks.values()), "a validation check failed"
# Tiny hand-checkable example (10 records) - verify by eye
toy = pd.DataFrame({"age": [23, 27, 25, 41, 44, 48, 62, 65, 38, 39],
                    "sex": ["F", "F", "F", "M", "M", "M", "F", "F", "M", "M"],
                    "race": ["White"] * 10, "marital_status": ["Never-married"] * 10,
                    "native_country": ["United-States"] * 10})
toy_g = generalize(toy, LEVELS["B"])
toy_g["class_size"] = class_sizes(toy_g)
toy_g  # expected: 20-29/F size 3, 40-49/M size 3, 60-69/F size 2 (suppressed at k=3), 30-39/M size 2 (suppressed)
""")

md("## 12. Save generated datasets")
code(r"""
directory.to_csv("data/generated/directory.csv", index=False)
directory_key.to_csv("data/keys/directory_key.csv", index=False)
files = {"A": "release_A_names_removed", "B": "release_B_k3", "C": "release_C_k3"}
for name, fn in files.items():
    releases[name]["release"].to_csv(f"data/generated/{fn}.csv", index=False)
    releases[name]["key"].to_csv(f"data/keys/{fn}_key.csv", index=False)
for (name, sens, l), (r2, k2) in ldiv_releases.items():
    fn = f"release_{name}_k3_l{l}_{sens}"
    r2.to_csv(f"data/generated/{fn}.csv", index=False); k2.to_csv(f"data/keys/{fn}_key.csv", index=False)
for name in "ABC":
    link_results[name].drop(columns=["record_id"]).to_csv(f"results/linkage_detail_{name}.csv", index=False)
summary = {
    "records": len(df), "targets": N_TARGETS, "k": K, "seed": SEED,
    "unique_reid_pct": {n: float(linkage_table.loc[n, "unique_correct_pct"]) for n in "ABC"},
    "expected_reid_pct": {n: float(linkage_table.loc[n, "expected_reid_pct"]) for n in "ABC"},
}
json.dump(summary, open("results/summary.json", "w"), indent=2)
sorted(os.listdir("data/generated")), sorted(os.listdir("results"))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "deidentification_experiment.ipynb")
print("wrote deidentification_experiment.ipynb with", len(cells), "cells")
