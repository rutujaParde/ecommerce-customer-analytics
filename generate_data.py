"""
Generate a SYNTHETIC e-commerce transactions file with the same columns as the
UCI "Online Retail II" dataset, so the project runs out of the box.

For your resume / GitHub, replace it with the REAL dataset (see README, Step 3).
Usage:  python -m src.generate_data
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "online_retail_synthetic.csv"

rng = np.random.default_rng(42)

START, END = pd.Timestamp("2024-12-01"), pd.Timestamp("2026-11-30")
N_CUSTOMERS = 3500
N_PRODUCTS = 450

COUNTRIES = ["United Kingdom", "Germany", "France", "EIRE", "Netherlands", "Spain",
             "Belgium", "Switzerland", "Portugal", "Australia", "Italy", "Norway"]
COUNTRY_P = np.array([86, 3.2, 2.8, 1.8, 1.4, 1.0, 0.8, 0.7, 0.6, 0.6, 0.6, 0.5], dtype=float)
COUNTRY_P /= COUNTRY_P.sum()

# month -> demand multiplier (Q4 gifting peak)
SEASON = {1: .8, 2: .8, 3: .9, 4: .9, 5: 1.0, 6: 1.0, 7: .95, 8: .95, 9: 1.15, 10: 1.3, 11: 1.8, 12: 1.4}

# (name, share, orders per active month, active-share-of-timeline, basket scale)
PROFILES = [
    ("champion", .10, 0.60, 1.0, 1.8),
    ("loyal",    .25, 0.30, 0.9, 1.2),
    ("occasion", .35, 0.10, 0.9, 0.9),
    ("at_risk",  .15, 0.30, 0.45, 1.0),   # used to buy, went quiet
    ("lost",     .15, 0.25, 0.20, 0.8),   # bought early, gone
]

ADJ = ["Vintage", "Retro", "Classic", "Floral", "Rustic", "Modern", "Glitter", "Ceramic", "Wooden", "Metal"]
ITEM = ["Mug", "Candle Holder", "Cushion Cover", "Tea Set", "Photo Frame", "Lantern", "Bag", "Notebook",
        "Wall Clock", "Storage Tin", "Bunting", "Heart Decoration", "Gift Box", "Jar Set", "Tray"]


def make_products():
    codes = [f"{rng.integers(10000, 99999)}{rng.choice(list('ABCD'))}" for _ in range(N_PRODUCTS)]
    codes = list(dict.fromkeys(codes))
    desc = [f"{rng.choice(ADJ).upper()} {rng.choice(ITEM).upper()} {rng.choice(['RED','BLUE','GREEN','PINK','IVORY'])}"
            for _ in codes]
    price = np.round(np.exp(rng.normal(1.0, 0.7, len(codes))).clip(0.3, 40), 2)
    pop = 1 / np.arange(1, len(codes) + 1) ** 0.8          # Zipf-like popularity
    rng.shuffle(pop)
    return pd.DataFrame({"StockCode": codes, "Description": desc, "Price": price, "pop": pop / pop.sum()})


def random_dates(n, lo, hi):
    """Random timestamps between lo and hi, weighted by monthly seasonality."""
    days = pd.date_range(lo, hi, freq="D")
    w = np.array([SEASON[d.month] * (0.35 if d.dayofweek == 5 else 1.0) for d in days])  # few Saturday orders
    d = rng.choice(days, size=n, p=w / w.sum())
    hours = rng.choice(np.arange(8, 19), size=n, p=np.array([5, 9, 12, 13, 11, 10, 11, 10, 8, 6, 3]) / 98)
    mins = rng.integers(0, 60, n)
    return pd.to_datetime(d) + pd.to_timedelta(hours, "h") + pd.to_timedelta(mins, "m")


def main():
    products = make_products()
    total_days = (END - START).days
    rows, inv = [], 500000

    names = [p[0] for p in PROFILES]
    shares = np.array([p[1] for p in PROFILES])
    prof_of_cust = rng.choice(len(PROFILES), N_CUSTOMERS, p=shares)

    for cid in range(12346, 12346 + N_CUSTOMERS):
        name, _, rate, active, scale = PROFILES[prof_of_cust[cid - 12346]]
        country = rng.choice(COUNTRIES, p=COUNTRY_P)
        # acquisition spread over the first ~70% of the timeline
        first = START + pd.Timedelta(days=int(rng.uniform(0, total_days * 0.7)))
        span_days = max(30, int(total_days * active))
        if name in ("at_risk", "lost"):
            last = min(END, first + pd.Timedelta(days=int(span_days * rng.uniform(0.6, 1.0))))
        else:
            last = END
        months = max(1, (last - first).days / 30)
        n_orders = max(1, rng.poisson(rate * months))
        dates = random_dates(n_orders, first, max(first + pd.Timedelta(days=1), last))
        dates = dates.sort_values()
        # a customer's first order lands on the first date so cohorts make sense
        for dt in dates:
            inv += 1
            n_lines = int(np.clip(rng.geometric(0.16) * scale, 1, 40))
            picks = rng.choice(len(products), size=min(n_lines, len(products)), replace=False, p=products["pop"].values)
            for p in picks:
                prod = products.iloc[p]
                qty = int(np.clip(rng.geometric(0.22) * (2 if rng.random() < 0.3 else 1) * scale, 1, 480))
                rows.append((str(inv), prod.StockCode, prod.Description, qty, dt, prod.Price, float(cid), country))

    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"])

    # ---- guest checkouts: no Customer ID (~20% of rows in the real dataset) -------------
    n_guest = int(len(df) * 0.22)
    guest = df.sample(n_guest, random_state=1).copy()
    guest["Invoice"] = (guest["Invoice"].astype(int) + 900000).astype(str)
    guest["Customer ID"] = np.nan
    df = pd.concat([df, guest], ignore_index=True)

    # ---- dirty data on purpose, so the cleaning step has real work to do -----------------
    canc = df.sample(frac=0.02, random_state=2).copy()
    canc["Invoice"] = "C" + canc["Invoice"]
    canc["Quantity"] = -canc["Quantity"]
    canc["InvoiceDate"] = canc["InvoiceDate"] + pd.Timedelta(days=2)
    dups = df.sample(frac=0.004, random_state=3)
    zero_price = df.sample(frac=0.002, random_state=4).copy()
    zero_price["Price"] = 0.0
    fees = df.sample(frac=0.003, random_state=5).copy()
    fees["StockCode"] = rng.choice(["POST", "M", "D", "BANK CHARGES"], len(fees))
    fees["Description"] = fees["StockCode"].map({"POST": "POSTAGE", "M": "Manual", "D": "Discount", "BANK CHARGES": "Bank Charges"})
    fees["Quantity"] = 1
    fees["Price"] = rng.uniform(5, 60, len(fees)).round(2)
    huge = df.sample(20, random_state=6).copy()
    huge["Quantity"] = rng.integers(5000, 20000, len(huge))
    df = pd.concat([df, canc, dups, zero_price, fees, huge], ignore_index=True)

    df = df.sort_values("InvoiceDate").reset_index(drop=True)
    df["InvoiceDate"] = df["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} rows -> {OUT}")


if __name__ == "__main__":
    main()
