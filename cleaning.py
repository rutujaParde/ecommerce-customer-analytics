"""Step 1: load and clean the raw transactions."""
from pathlib import Path
import pandas as pd

NON_PRODUCT_REGEX = r"^(POST|D|M|DOT|BANK CHARGES|AMAZONFEE|C2|S|B|CRUK|ADJUST.*|TEST.*|GIFT.*)$"


def load_raw(path) -> pd.DataFrame:
    """Reads CSV or the original UCI Excel file (all sheets are stacked)."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.concat(pd.read_excel(path, sheet_name=None).values(), ignore_index=True)
    else:
        df = pd.read_csv(path)
    # UCI v1 and v2 use slightly different column names -> unify
    df = df.rename(columns={"Invoice": "InvoiceNo", "Customer ID": "CustomerID", "Price": "UnitPrice"})
    return df


def clean(df: pd.DataFrame):
    """Returns (clean_df, report). Every removal is counted so you can quote it in your README."""
    report = {"raw_rows": len(df)}
    df = df.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    n = len(df)
    df = df.drop_duplicates()
    report["duplicate_rows_removed"] = n - len(df)

    cancelled = df["InvoiceNo"].str.startswith("C")
    report["cancelled_rows_removed"] = int(cancelled.sum())
    df = df[~cancelled]

    non_product = df["StockCode"].astype(str).str.match(NON_PRODUCT_REGEX, case=False)
    report["non_product_rows_removed"] = int(non_product.sum())
    df = df[~non_product]

    bad = (df["Quantity"] <= 0) | (df["UnitPrice"] <= 0)
    report["invalid_qty_or_price_removed"] = int(bad.sum())
    df = df[~bad]

    cap = df["Quantity"].quantile(0.9999)
    outliers = df["Quantity"] > cap
    report["quantity_outliers_removed"] = int(outliers.sum())
    df = df[~outliers]

    df = df.assign(Revenue=df["Quantity"] * df["UnitPrice"])
    report["missing_customer_id_rows"] = int(df["CustomerID"].isna().sum())
    report["missing_customer_id_pct"] = round(df["CustomerID"].isna().mean() * 100, 1)
    report["clean_rows"] = len(df)
    return df.reset_index(drop=True), report


def customers_only(df: pd.DataFrame) -> pd.DataFrame:
    """Customer-level analysis (RFM, clustering, cohorts) needs a Customer ID."""
    out = df.dropna(subset=["CustomerID"]).copy()
    out["CustomerID"] = out["CustomerID"].astype(int)
    return out
