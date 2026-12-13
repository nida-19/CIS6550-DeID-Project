"""Unit tests for src/deid.py.  Run from the project root:  python -m pytest -q"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd
import pytest
from deid import (QI, LEVELS, generalize, class_sizes, is_k_anonymous, make_release, linkage_attack,
                  summarize_linkage, enforce_l_diversity, laplace_count, dp_histogram, differencing_attack,
                  age_band, to_age20, best_balanced_accuracy, tvd)


@pytest.fixture
def toy():
    # 10 hand-made records; QI classes under level B are easy to verify by eye
    return pd.DataFrame({
        "record_id": range(10),
        "age": [23, 27, 25, 41, 44, 48, 62, 65, 38, 39],
        "sex": ["F", "F", "F", "M", "M", "M", "F", "F", "M", "M"],
        "race": ["White"] * 10,
        "marital_status": ["Never-married"] * 10,
        "native_country": ["United-States"] * 9 + ["Canada"],
        "education": ["HS-grad"] * 10, "workclass": ["Private"] * 10, "hours_per_week": [40] * 10,
        "income": ["<=50K", ">50K", "<=50K", ">50K", ">50K", ">50K", "<=50K", "<=50K", "<=50K", ">50K"],
        "occupation": ["Sales"] * 10,
    })


def test_age_bands_nest():
    ages = pd.Series(range(17, 91))
    b10, b20 = age_band(ages, 10), age_band(ages, 20)
    assert (to_age20(b10) == b20).all()
    assert (to_age20(ages.astype(str)) == b20).all()


def test_generalize_B(toy):
    g = generalize(toy, LEVELS["B"])
    assert list(g.age[:3]) == ["20-29"] * 3
    assert g.native_country.iloc[-1] == "Other-North-America"
    assert set(g.marital_status) == {"Never-married"}


def test_class_sizes_and_suppression(toy):
    rel, key, sup = make_release(toy, LEVELS["B"], 3, np.random.default_rng(0))
    # classes: 20-29/F (3), 40-49/M (3), 60-69/F (2), 30-39/M/US (1), 30-39/M/Canada (1)
    assert len(rel) == 6 and sorted(sup) == [6, 7, 8, 9]
    assert is_k_anonymous(rel, 3)
    assert not {"record_id", "person_name", "fnlwgt"} & set(rel.columns)
    assert len(rel) + len(sup) == len(toy)


def test_linkage_outcomes(toy):
    directory = toy[QI].copy(); directory.insert(0, "person_name", [f"p{i}" for i in range(10)])
    dkey = pd.DataFrame({"person_name": directory.person_name, "record_id": toy.record_id})
    rel, key, _ = make_release(toy, LEVELS["A"], None, np.random.default_rng(0))
    res = linkage_attack(rel, key, directory, dkey, LEVELS["A"])
    assert (res.outcome == "unique_correct").all()          # all exact QI combos are unique
    relB, keyB, _ = make_release(toy, LEVELS["B"], 3, np.random.default_rng(0))
    resB = linkage_attack(relB, keyB, directory, dkey, LEVELS["B"])
    s = summarize_linkage(resB)
    assert s["unique_correct"] == 0 and s["ambiguous"] == 6 and s["no_match"] == 4
    assert np.isclose(resB.p_reid.sum(), 2.0)               # two classes of 3 -> 6 * 1/3


def test_l_diversity(toy):
    rel, key, _ = make_release(toy, LEVELS["B"], 3, np.random.default_rng(0))
    r2, k2 = enforce_l_diversity(rel, key, "income", 2)
    # 40-49/M class is all >50K -> homogeneous -> suppressed
    assert len(r2) == 3 and r2.groupby(QI)["income"].nunique().min() >= 2


def test_laplace_scale():
    z = laplace_count(np.zeros(400000), 0.25, np.random.default_rng(1))
    assert abs(np.mean(np.abs(z)) - 4.0) < 0.05             # E|Lap(b)| = b = 1/eps


def test_dp_histogram_postprocessing(toy):
    h = dp_histogram(toy, ["sex", "income"], 0.5, np.random.default_rng(2))
    assert h.true_count.sum() == len(toy)
    assert (h.noisy_count >= 0).all() and h.noisy_count.dtype.kind == "i"


def test_differencing_attack_exact(toy):
    targets = toy[QI]
    t = differencing_attack(toy, targets, None, np.random.default_rng(0))
    truth = toy.income.eq(">50K").to_numpy()
    assert (t.guess_hi.to_numpy() == truth).all()           # exact counts leak every unique target


def test_dp_bound_and_tvd():
    assert best_balanced_accuracy(0) == 0.5
    assert tvd(pd.Series({"a": 1, "b": 1}), pd.Series({"a": 2, "b": 2})) == 0
