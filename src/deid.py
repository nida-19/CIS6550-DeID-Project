"""
deid.py - library for the CIS*6550 de-identification project.

Experiment on the UCI Adult (Census Income) dataset:
  * linkage (re-identification) attack against a names-removed release,
  * generalization + suppression to reach k-anonymity,
  * l-diversity / homogeneity checks,
  * differential privacy (Laplace output perturbation) and a differencing attack.

Every function is deterministic given a numpy Generator / seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]

# Quasi-identifiers (QIs): attributes an attacker could find in a public
# directory (voter list, social-media profile, people-search site).
QI = ["age", "sex", "race", "marital_status", "native_country"]

# Attributes we treat as sensitive.
SENSITIVE = ["income", "occupation"]

# Non-identifying attributes kept in every release (analysts' payload).
PAYLOAD = ["education", "workclass", "hours_per_week"]

RELEASE_COLUMNS = QI + PAYLOAD + SENSITIVE


def load_adult(path: str) -> pd.DataFrame:
    """Load adult.data, drop rows with missing values, add a stable record_id."""
    df = pd.read_csv(path, names=ADULT_COLUMNS, skipinitialspace=True, na_values="?")
    df = df.dropna().reset_index(drop=True)
    df.insert(0, "record_id", np.arange(len(df)))
    return df


# ---------------------------------------------------------------------------
# 2. Attacker directory (simulated auxiliary knowledge)
# ---------------------------------------------------------------------------
FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery",
    "Quinn", "Parker", "Rowan", "Sasha", "Reese", "Drew", "Emerson", "Hayden",
    "Kendall", "Logan", "Micah", "Noel", "Peyton", "Remy", "Skyler", "Tatum",
]
LAST_NAMES = [
    "Archer", "Bennett", "Calder", "Dawson", "Ellison", "Fairbank", "Garner",
    "Hollis", "Irving", "Jansen", "Keller", "Lowry", "Marlow", "Norland",
    "Oakley", "Prescott", "Quimby", "Rowley", "Sutter", "Thorne", "Upton",
    "Vance", "Whitlock", "Yardley",
]


def build_directory(df: pd.DataFrame, n_targets: int, rng: np.random.Generator):
    """Sample n_targets people from the dataset and give each a fictional name.

    Returns (directory, directory_key):
      directory      - what the attacker holds: name + QI values (no record_id)
      directory_key  - evaluation-only mapping name -> record_id
    """
    idx = rng.choice(len(df), size=n_targets, replace=False)
    sample = df.iloc[idx]
    names = [
        f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)} #{i:04d}"
        for i in range(n_targets)
    ]
    directory = sample[QI].copy()
    directory.insert(0, "person_name", names)
    directory = directory.reset_index(drop=True)
    key = pd.DataFrame({"person_name": names, "record_id": sample["record_id"].to_numpy()})
    return directory, key


# ---------------------------------------------------------------------------
# 3. Generalization hierarchies
# ---------------------------------------------------------------------------
REGION = {
    "United-States": "United-States",
    # Other North America / US territories
    "Canada": "Other-North-America", "Outlying-US(Guam-USVI-etc)": "Other-North-America",
    # Latin America & Caribbean
    **{c: "Latin-America-Caribbean" for c in [
        "Mexico", "Puerto-Rico", "El-Salvador", "Cuba", "Jamaica", "Dominican-Republic",
        "Guatemala", "Columbia", "Haiti", "Nicaragua", "Peru", "Ecuador",
        "Trinadad&Tobago", "Honduras"]},
    # Asia
    **{c: "Asia" for c in [
        "Philippines", "India", "China", "Vietnam", "Japan", "Taiwan", "Iran", "Hong",
        "Thailand", "Cambodia", "Laos", "South"]},
    # Europe
    **{c: "Europe" for c in [
        "Germany", "England", "Italy", "Poland", "Portugal", "Greece", "France",
        "Ireland", "Yugoslavia", "Scotland", "Hungary", "Holand-Netherlands"]},
}

MARITAL_3 = {
    "Married-civ-spouse": "Married", "Married-AF-spouse": "Married",
    "Married-spouse-absent": "Married", "Never-married": "Never-married",
    "Divorced": "Previously-married", "Separated": "Previously-married",
    "Widowed": "Previously-married",
}


def age_band(age: pd.Series, width: int) -> pd.Series:
    """10-year bands: '<20','20-29',...,'90+'; 20-year bands: '17-29','30-49','50-69','70+'.

    The two band systems nest: every 10-year band lies inside one 20-year band.
    """
    a = age.astype(int)
    if width == 1:
        return a.astype(str)
    if width == 10:
        lo = (a // 10) * 10
        out = lo.astype(str) + "-" + (lo + 9).astype(str)
        out = out.where(a >= 20, "<20")
        return out.where(a < 90, "90+")
    if width == 20:
        bins = [0, 30, 50, 70, 200]
        labels = ["17-29", "30-49", "50-69", "70+"]
        return pd.cut(a, bins=bins, labels=labels, right=False).astype(str)
    raise ValueError(width)


# A "level" describes how each QI is generalized in a release.
LEVELS = {
    "A": {"age": 1, "sex": "exact", "race": "exact", "marital_status": "exact", "native_country": "exact"},
    "B": {"age": 10, "sex": "exact", "race": "exact", "marital_status": "3-group", "native_country": "region"},
    "C": {"age": 20, "sex": "exact", "race": "white/non-white", "marital_status": "married/not", "native_country": "US/non-US"},
}


def generalize(df: pd.DataFrame, level: dict) -> pd.DataFrame:
    """Return a copy with the QI columns generalized according to `level`."""
    out = df.copy()
    out["age"] = age_band(df["age"], level["age"])
    if "race" in df:
        if level["race"] == "white/non-white":
            out["race"] = np.where(df["race"] == "White", "White", "Non-white")
    if "marital_status" in df:
        if level["marital_status"] == "3-group":
            out["marital_status"] = df["marital_status"].map(MARITAL_3)
        elif level["marital_status"] == "married/not":
            out["marital_status"] = np.where(
                df["marital_status"].map(MARITAL_3) == "Married", "Married", "Not-married")
    if "native_country" in df:
        if level["native_country"] == "region":
            out["native_country"] = df["native_country"].map(REGION)
        elif level["native_country"] == "US/non-US":
            out["native_country"] = np.where(
                df["native_country"] == "United-States", "United-States", "Non-US")
    return out


# ---------------------------------------------------------------------------
# 4. k-anonymity: equivalence classes and suppression
# ---------------------------------------------------------------------------
def class_sizes(df: pd.DataFrame, qi=QI) -> pd.Series:
    """Size of the equivalence class (rows sharing all QI values) of every row."""
    return df.groupby(qi, observed=True)[qi[0]].transform("size")


def is_k_anonymous(df: pd.DataFrame, k: int, qi=QI) -> bool:
    return len(df) == 0 or int(class_sizes(df, qi).min()) >= k


def make_release(df: pd.DataFrame, level: dict, k: int | None, rng: np.random.Generator):
    """Build a protected release.

    Steps: drop direct identifiers (only RELEASE_COLUMNS are kept, so record_id,
    fnlwgt etc. vanish), generalize QIs, suppress rows in classes smaller than k,
    shuffle rows so row order cannot be used for linking.

    Returns (release, key, suppressed_ids)
      release        - the public table (no identifiers)
      key            - evaluation-only mapping release_row -> record_id
      suppressed_ids - record_ids removed by suppression
    """
    g = generalize(df, level)
    if k is not None and k > 1:
        keep = class_sizes(g) >= k
    else:
        keep = pd.Series(True, index=g.index)
    kept = g[keep]
    order = rng.permutation(len(kept))
    kept = kept.iloc[order]
    release = kept[RELEASE_COLUMNS].reset_index(drop=True)
    key = pd.DataFrame({"release_row": np.arange(len(kept)), "record_id": kept["record_id"].to_numpy()})
    suppressed_ids = df.loc[~keep.to_numpy(), "record_id"].to_numpy()
    return release, key, suppressed_ids


# ---------------------------------------------------------------------------
# 5. Linkage attack
# ---------------------------------------------------------------------------
def linkage_attack(release: pd.DataFrame, key: pd.DataFrame, directory: pd.DataFrame,
                   directory_key: pd.DataFrame, level: dict, qi=QI) -> pd.DataFrame:
    """Match every directory entry to the release on (generalized) QIs.

    The attacker generalizes the directory values the same way as the release
    (the generalization scheme is assumed public) and counts matching rows.
    Outcomes per target:
      unique_correct - exactly one matching row and it is the target
      unique_wrong   - exactly one matching row but it is someone else
                       (possible only when the target was suppressed)
      ambiguous      - two or more matching rows
      no_match       - no matching rows
    p_reid = probability the attacker picks the right row by guessing uniformly
    among the matches (0 if the target is not among them).
    """
    gdir = generalize(directory, level)
    counts = release.groupby(qi, observed=True).size().rename("n_matches").reset_index()
    res = gdir.merge(counts, on=qi, how="left")
    res["n_matches"] = res["n_matches"].fillna(0).astype(int)
    res = res.merge(directory_key, on="person_name", how="left")
    res["target_released"] = res["record_id"].isin(key["record_id"])

    def outcome(r):
        if r.n_matches == 0:
            return "no_match"
        if r.n_matches == 1:
            return "unique_correct" if r.target_released else "unique_wrong"
        return "ambiguous"

    res["outcome"] = res.apply(outcome, axis=1)
    res["p_reid"] = np.where(res["target_released"] & (res["n_matches"] > 0),
                             1.0 / res["n_matches"].clip(lower=1), 0.0)
    return res


def summarize_linkage(res: pd.DataFrame) -> dict:
    n = len(res)
    oc = res["outcome"].value_counts()
    return {
        "targets": n,
        "unique_correct": int(oc.get("unique_correct", 0)),
        "unique_wrong": int(oc.get("unique_wrong", 0)),
        "ambiguous": int(oc.get("ambiguous", 0)),
        "no_match": int(oc.get("no_match", 0)),
        "targets_suppressed": int((~res["target_released"]).sum()),
        "unique_correct_pct": 100 * oc.get("unique_correct", 0) / n,
        "expected_reid_pct": 100 * res["p_reid"].mean(),
        "median_matches_if_released": float(res.loc[res.target_released, "n_matches"].median()),
    }


# ---------------------------------------------------------------------------
# 6. l-diversity / homogeneity
# ---------------------------------------------------------------------------
def diversity_table(release: pd.DataFrame, sensitive: str, qi=QI) -> pd.DataFrame:
    """Per equivalence class: size and number of distinct sensitive values."""
    t = release.groupby(qi, observed=True)[sensitive].agg(size="size", distinct="nunique")
    return t.reset_index()


def homogeneity_summary(release: pd.DataFrame, sensitive: str, l: int, qi=QI) -> dict:
    t = diversity_table(release, sensitive, qi)
    hom = t["distinct"] == 1
    below_l = t["distinct"] < l
    return {
        "sensitive": sensitive,
        "classes": len(t),
        "homogeneous_classes": int(hom.sum()),
        "records_in_homogeneous_classes": int(t.loc[hom, "size"].sum()),
        "records_in_homogeneous_pct": 100 * t.loc[hom, "size"].sum() / max(len(release), 1),
        f"records_in_classes_below_l{l}_pct": 100 * t.loc[below_l, "size"].sum() / max(len(release), 1),
    }


def enforce_l_diversity(release: pd.DataFrame, key: pd.DataFrame, sensitive: str, l: int, qi=QI):
    """Suppress every equivalence class with fewer than l distinct sensitive values."""
    distinct = release.groupby(qi, observed=True)[sensitive].transform("nunique")
    keep = (distinct >= l).to_numpy()
    rel = release[keep].reset_index(drop=True)
    k2 = key[keep].reset_index(drop=True)
    k2["release_row"] = np.arange(len(k2))
    return rel, k2


# ---------------------------------------------------------------------------
# 7. Utility / information loss
# ---------------------------------------------------------------------------
def ncp(level: dict, df: pd.DataFrame) -> float:
    """Normalized Certainty Penalty (Xu et al., 2006) averaged over QIs and rows.

    numeric (age):  (max - min of the ages covered by the released band) / (global max - min)
    categorical:    (#original values covered by the released value - 1) / (#domain values - 1)
    0 = no generalization, 1 = attribute fully suppressed.
    """
    g = generalize(df, level)
    a = df["age"].astype(int)
    span = (a.groupby(g["age"]).transform("max") - a.groupby(g["age"]).transform("min")).to_numpy()
    pens = [span / (a.max() - a.min())]
    for col in ["sex", "race", "marital_status", "native_country"]:
        dom = df[col].nunique()
        leaves = df[col].groupby(g[col]).transform("nunique").to_numpy()
        pens.append((leaves - 1) / (dom - 1))
    return float(np.mean(np.vstack(pens)))


def discernibility(release_size: int, class_sizes_: pd.Series, n_suppressed: int, n_total: int) -> float:
    """Discernibility metric (Bayardo & Agrawal, 2005): sum |E|^2 + |suppressed| * N."""
    return float((class_sizes_ ** 2).sum() + n_suppressed * n_total)


_TO20 = {"<20": "17-29", "20-29": "17-29", "30-39": "30-49", "40-49": "30-49",
         "50-59": "50-69", "60-69": "50-69", "70-79": "70+", "80-89": "70+", "90+": "70+",
         "17-29": "17-29", "30-49": "30-49", "50-69": "50-69", "70+": "70+"}


def to_age20(age: pd.Series) -> pd.Series:
    """Map exact ages, 10-year bands or 20-year bands to the common 20-year band."""
    s = age.astype(str)
    exact = s.str.fullmatch(r"\d+")
    out = s.map(_TO20)
    if exact.any():
        out[exact] = age_band(s[exact].astype(int), 20)
    return out


def income_rate_table(df: pd.DataFrame) -> pd.Series:
    """Share of >50K by 20-year age band x sex (an example analyst query).

    Works on raw or generalized data because 10-year bands nest in 20-year bands.
    """
    hi = (df["income"] == ">50K").astype(float)
    return hi.groupby([to_age20(df["age"]).rename("age20"), df["sex"]]).mean()


def tvd(p: pd.Series, q: pd.Series) -> float:
    """Total variation distance between two categorical distributions."""
    p = p / p.sum()
    q = q / q.sum()
    idx = p.index.union(q.index)
    return 0.5 * float((p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum())


# ---------------------------------------------------------------------------
# 8. Differential privacy (Laplace output perturbation)
# ---------------------------------------------------------------------------
def laplace_count(true_count, epsilon: float, rng: np.random.Generator, sensitivity: float = 1.0, size=None):
    """epsilon-DP count: true value + Laplace(0, sensitivity/epsilon) noise.

    A counting query changes by at most 1 when one person is added/removed,
    so its L1 sensitivity is 1.
    """
    scale = sensitivity / epsilon
    return np.asarray(true_count, dtype=float) + rng.laplace(0.0, scale, size=size if size is not None else np.shape(true_count))


def dp_histogram(df: pd.DataFrame, by: list[str], epsilon: float, rng: np.random.Generator) -> pd.DataFrame:
    """Release a contingency table with Laplace noise on every cell.

    Cells are disjoint (each person falls in exactly one), so by PARALLEL
    composition the whole table costs epsilon, not epsilon x #cells.
    Post-processing (rounding, clipping at 0) does not weaken the guarantee.
    """
    true = df.groupby(by, observed=True).size().rename("true_count").reset_index()
    noisy = laplace_count(true["true_count"].to_numpy(), epsilon, rng)
    true["noisy_count_raw"] = noisy
    true["noisy_count"] = np.clip(np.round(noisy), 0, None).astype(int)  # post-processing
    return true


def differencing_attack(df: pd.DataFrame, targets: pd.DataFrame, epsilon: float | None,
                        rng: np.random.Generator, repeats: int = 1, qi=QI) -> pd.DataFrame:
    """Differencing attack on a counting-query interface.

    Q1 = COUNT(income > 50K)                                 over everyone
    Q2 = COUNT(income > 50K AND QI != target's QI values)    excludes target's class
    Q1 - Q2 = number of >50K people in the target's QI class; if the class has
    size 1 this is exactly the target's income bit.

    With epsilon=None the interface answers exactly. Otherwise each answer gets
    fresh Laplace(1/epsilon) noise. The attacker may ask each query `repeats`
    times and average; by SEQUENTIAL composition the total cost is
    2 * repeats * epsilon.

    Attacker's guess: '>50K' iff the estimated difference > 0.5.
    """
    hi = (df["income"] == ">50K").astype(int)
    q1_true = int(hi.sum())
    cls_hi = df.assign(_hi=hi).groupby(qi, observed=True)["_hi"].sum().rename("class_hi").reset_index()
    t = targets.merge(cls_hi, on=qi, how="left")
    q2_true = q1_true - t["class_hi"].to_numpy()
    n = len(t)
    if epsilon is None:
        est = (q1_true - q2_true).astype(float)
    else:
        q1 = laplace_count(np.full((n, repeats), q1_true), epsilon, rng).mean(axis=1)
        q2 = laplace_count(np.repeat(q2_true[:, None], repeats, axis=1), epsilon, rng).mean(axis=1)
        est = q1 - q2
    t["estimate"] = est
    t["guess_hi"] = est > 0.5
    return t


def best_balanced_accuracy(total_epsilon: float) -> float:
    """Upper bound on balanced accuracy of distinguishing two neighbouring
    databases under total_epsilon-DP: e^eps / (1 + e^eps)."""
    return float(np.exp(total_epsilon) / (1 + np.exp(total_epsilon)))
