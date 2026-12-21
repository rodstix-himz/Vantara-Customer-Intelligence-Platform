import pandas as pd
import pytest

from src.data.clean import clean_transactions, is_product_code
from src.data.load import standardize
from src.data.synthetic import generate_transactions
from src.data.validate import DataValidationError, validate_transactions


@pytest.fixture(scope="module")
def raw():
    return standardize(generate_transactions(300, seed=1))


def test_product_code_rule():
    assert is_product_code("85123A") and is_product_code("10002")
    assert not any(is_product_code(c) for c in ["POST", "M", "BANK CHARGES", "DOT", "gift_0001_10"])


def test_cleaning_rules(raw, cfg):
    clean = clean_transactions(raw, cfg)
    assert (clean["price"] > 0).all()  # zero/negative prices removed
    assert clean["quantity"].abs().max() < cfg["cleaning"]["max_abs_quantity"]  # absurd entry removed
    assert clean["is_return"].any() and (clean.loc[clean["is_return"], "quantity"] < 0).all()  # returns kept + flagged
    assert clean["customer_id"].isna().any()  # guest rows are kept for product-level analysis
    assert set(clean.loc[~clean["is_product"], "stock_code"]) >= {"POST"}
    assert clean["description"].notna().mean() > 0.99  # descriptions back-filled per StockCode
    assert {"line_total", "category"} <= set(clean.columns)


def test_validation_passes_on_good_data(raw, cfg):
    assert validate_transactions(raw, cfg)["rows"] == len(raw)


def test_validation_fails_loudly(raw, cfg):
    with pytest.raises(DataValidationError, match="missing columns"):
        validate_transactions(raw.drop(columns=["price"]), cfg)
    bad = raw.copy()
    bad["customer_id"] = pd.NA
    with pytest.raises(DataValidationError, match="null rate"):
        validate_transactions(bad, cfg)
    old = raw.copy()
    old["invoice_date"] = old["invoice_date"] - pd.Timedelta(days=5000)
    with pytest.raises(DataValidationError, match="outside"):
        validate_transactions(old, cfg)
