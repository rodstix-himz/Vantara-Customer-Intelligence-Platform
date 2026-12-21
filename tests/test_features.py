"""Feature tests, including the point-in-time leakage tests required by the PRD (section 7)."""

import numpy as np
import pandas as pd
import pytest

from src.features.build import BASE_FEATURES, build_features, build_targets
from src.features.preprocess import Preprocessor, split_data

CUTOFF = pd.Timestamp("2011-06-01")


def test_rfm_values_are_correct(tiny_tx):
    f = build_features(tiny_tx, CUTOFF).set_index("customer_id")
    c1 = f.loc[1]
    assert c1["frequency"] == 3  # invoices 1, 2, 3 (return + postage excluded)
    assert c1["recency_days"] == pytest.approx((CUTOFF - pd.Timestamp("2011-05-20")).days)
    assert c1["monetary_total"] == pytest.approx(2 * 5 + 1 * 20 + 4 * 5)  # 50
    assert c1["return_rate"] == pytest.approx(5 / 50)
    assert c1["historical_clv"] == pytest.approx(45)
    assert c1["tenure_days"] == pytest.approx((CUTOFF - pd.Timestamp("2011-01-10")).days)
    assert f.loc[2, "frequency"] == 1 and f.loc[2, "gap_mean"] == f.loc[2, "tenure_days"]  # single-order fallback


def test_customer_with_only_future_purchases_is_absent(tiny_tx):
    assert 3 not in set(build_features(tiny_tx, CUTOFF)["customer_id"])


def test_no_leakage_future_rows_do_not_change_features(tiny_tx):
    """Deleting or altering everything on/after the cutoff must leave every feature identical."""
    base = build_features(tiny_tx, CUTOFF)
    past_only = tiny_tx[tiny_tx["invoice_date"] < CUTOFF]
    mutated = tiny_tx.copy()
    future = mutated["invoice_date"] >= CUTOFF
    mutated.loc[future, ["quantity", "price"]] = [9999, 9999]
    mutated.loc[future, "line_total"] = 9999 * 9999
    for other in (past_only, mutated):
        pd.testing.assert_frame_equal(base, build_features(other, CUTOFF), check_exact=False)


def test_targets_use_only_the_future_window(tiny_tx):
    t = build_targets(tiny_tx, CUTOFF, churn_days=90, clv_days=180, customer_ids=[1, 2, 3]).set_index("customer_id")
    assert t.loc[1, "churn"] == 0 and t.loc[1, "clv_future"] == pytest.approx(500)  # bought 100 x 5 on 2011-06-15
    assert t.loc[2, "churn"] == 1 and t.loc[2, "clv_future"] == 0
    # shortening the window to 10 days -> customer 1 (bought on day 14) counts as churned
    assert build_targets(tiny_tx, CUTOFF, 10, 10, [1]).iloc[0]["churn"] == 1


def test_feature_table_has_expected_columns(tiny_tx):
    f = build_features(tiny_tx, CUTOFF)
    assert set(BASE_FEATURES) <= set(f.columns) and f["engagement_score"].between(0, 100).all()
    assert not f[BASE_FEATURES].isna().any().any()


def test_split_is_stratified_and_disjoint(cfg):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"customer_id": range(1000), "churn": rng.random(1000) < 0.4})
    df["churn"] = df["churn"].astype(int)
    s = split_data(df, cfg)
    assert [len(s[k]) for k in ("train", "val", "test")] == [700, 150, 150]
    assert abs(s["train"]["churn"].mean() - s["test"]["churn"].mean()) < 0.02
    assert not set(s["train"]["customer_id"]) & set(s["test"]["customer_id"])


def test_preprocessor_is_fit_on_train_and_reusable(tmp_path, tiny_tx):
    f = build_features(tiny_tx, CUTOFF)
    pre = Preprocessor(top_countries=1).fit(f)
    path = tmp_path / "p.joblib"
    pre.save(path)
    again = Preprocessor.load(path)
    np.testing.assert_allclose(pre.transform_scaled(f), again.transform_scaled(f))
    assert list(pre.transform_tree(f).columns) == pre.feature_names_
