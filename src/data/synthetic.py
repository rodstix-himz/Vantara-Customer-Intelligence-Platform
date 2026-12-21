"""Synthetic generator that mirrors the schema and the known data-quality problems of *Online Retail II*.

It exists so the whole project runs offline and so tests are fast. It is **not** a substitute for the real
dataset: results from synthetic data only prove the code works, they say nothing about real customers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2009-12-01")
END = pd.Timestamp("2011-12-09 17:00")

_ADJ = ["RED", "BLUE", "VINTAGE", "RETRO", "PINK", "GREEN", "WHITE", "IVORY", "SPOTTY", "FLORAL"]
_NOUNS = {
    "christmas": ["CHRISTMAS TREE DECORATION", "SANTA FIGURINE", "XMAS GARLAND", "ADVENT CALENDAR"],
    "lighting": ["HANGING LANTERN", "SCENTED CANDLE", "T-LIGHT HOLDER", "TABLE LAMP"],
    "bags": ["SHOPPER BAG", "PICNIC BASKET", "COIN PURSE", "JUMBO BAG"],
    "kitchen": ["TEA MUG", "CAKE PLATE", "BAKING BOWL", "STORAGE JAR", "LUNCH BOX"],
    "stationery_gifts": ["GREETING CARD", "NOTEBOOK", "GIFT WRAP", "STICKER SET", "PENCIL SET"],
    "home_decor": ["PICTURE FRAME", "CUSHION COVER", "WOODEN SIGN", "HEART DECORATION", "WALL CLOCK"],
    "other": ["PARTY BUNTING", "TOY CAR", "GARDEN GNOME", "SEWING KIT"],
}
_MONTH_WEIGHT = np.array([0.8, 0.75, 0.85, 0.9, 0.9, 0.9, 0.85, 0.85, 1.05, 1.2, 1.5, 1.4])


def _catalogue(rng: np.random.Generator, n_products: int = 320) -> pd.DataFrame:
    rows = []
    cats = list(_NOUNS)
    for i in range(n_products):
        cat = cats[rng.integers(len(cats))]
        noun = _NOUNS[cat][rng.integers(len(_NOUNS[cat]))]
        desc = f"{_ADJ[rng.integers(len(_ADJ))]} {noun}"
        rows.append((f"{10000 + i * 7}", desc, cat, float(np.round(np.exp(rng.normal(0.9, 0.7)), 2))))
    return pd.DataFrame(rows, columns=["StockCode", "Description", "category", "base_price"])


def generate_transactions(n_customers: int = 2500, seed: int = 7) -> pd.DataFrame:
    """Return a DataFrame with the exact raw columns of the Online Retail II workbook."""
    rng = np.random.default_rng(seed)
    cat = _catalogue(rng)
    codes, descs, prices = cat["StockCode"].to_numpy(), cat["Description"].to_numpy(), cat["base_price"].to_numpy()
    cat_names = list(_NOUNS)
    by_cat = [np.flatnonzero(cat["category"].to_numpy() == c) for c in cat_names]
    span_days = (END - START).days
    countries = np.array(["United Kingdom", "Germany", "France", "EIRE", "Spain", "Netherlands", "Belgium", "Australia"])
    country_p = np.array([0.88, 0.03, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01])

    records: list[tuple] = []
    invoice_no = 489000

    def add_order(customer, date, country, pref, bulk=False):
        nonlocal invoice_no
        invoice_no += 1
        n_lines = int(np.clip(rng.poisson(6), 1, 30))
        cats = rng.choice(len(cat_names), size=n_lines, p=pref)
        lines = []
        for ci in cats:
            pi = by_cat[ci][rng.integers(len(by_cat[ci]))]
            qty = int(np.clip(np.round(np.exp(rng.normal(1.6 if not bulk else 3.4, 0.7))), 1, 4000))
            price = round(float(prices[pi]) * (0.8 if rng.random() < 0.10 else 1.0), 2)
            lines.append((str(invoice_no), codes[pi], descs[pi], qty, date, price, customer, country))
        if rng.random() < 0.30:  # postage - administrative, non-product code
            lines.append((str(invoice_no), "POST", "POSTAGE", 1, date, 18.0, customer, country))
        if rng.random() < 0.004:
            lines.append((str(invoice_no), "M", "Manual", 1, date, float(rng.integers(5, 400)), customer, country))
        if rng.random() < 0.002:
            lines.append((str(invoice_no), "BANK CHARGES", "Bank Charges", 1, date, 15.0, customer, country))
        records.extend(lines)
        if rng.random() < 0.05 and lines:  # return: negative quantity under an invoice prefixed with "C"
            rdate = date + pd.Timedelta(days=int(rng.integers(1, 12)), hours=1)
            if rdate <= END:
                invoice_no += 1
                ln = lines[int(rng.integers(len(lines)))]
                records.append((f"C{invoice_no}", ln[1], ln[2], -int(max(1, ln[3] // 2)), rdate, ln[5], customer, country))

    for cid in range(n_customers):
        customer = 12000 + cid
        join_day = int(rng.beta(1.2, 2.0) * span_days * 0.92)
        rate = float(np.exp(rng.normal(np.log(1 / 38), 0.7)))  # orders per day while the customer is active
        life = float(rng.exponential(330))  # days until the customer silently churns
        if rng.random() < 0.25:
            life = 1e9  # loyal customers
        bulk = rng.random() < 0.03
        country = str(rng.choice(countries, p=country_p))
        pref = rng.dirichlet(np.full(len(cat_names), 0.6))  # each customer favours a few categories
        t, end_day, first = float(join_day), min(span_days, join_day + life), True
        while t <= end_day:
            date = START + pd.Timedelta(days=t, hours=int(rng.integers(8, 17)), minutes=int(rng.integers(0, 60)))
            if date <= END and (first or rng.random() < _MONTH_WEIGHT[date.month - 1] / _MONTH_WEIGHT.max()):
                add_order(customer, date, country, pref, bulk=bulk)
                first = False
            t += rng.exponential(1 / rate)

    # guest checkouts (missing Customer ID) ~ 18 % of rows
    n_guest = int(len(records) * 0.2 / 6)
    flat = np.full(len(cat_names), 1 / len(cat_names))
    for _ in range(n_guest):
        date = START + pd.Timedelta(days=float(rng.uniform(0, span_days - 1)), hours=10)
        add_order(None, date, str(rng.choice(countries, p=country_p)), flat)

    df = pd.DataFrame.from_records(
        records, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    )
    # known quality issues: exact duplicates, zero prices, missing descriptions, one absurd data-entry error
    dup = df.sample(frac=0.003, random_state=seed)
    zero = df.sample(frac=0.002, random_state=seed + 1).assign(Price=0.0, Invoice=lambda d: d.Invoice + "Z")
    df = pd.concat([df, dup, zero], ignore_index=True)
    df.loc[df.sample(frac=0.002, random_state=seed + 2).index, "Description"] = None
    err = df.iloc[[0]].copy()
    err["Quantity"] = 80995
    err["Invoice"] = "541431"
    df = pd.concat([df, err], ignore_index=True)
    return df.sort_values("InvoiceDate").reset_index(drop=True)
