"""Step 3: RFM (Recency, Frequency, Monetary) scoring and rule-based segments."""
import pandas as pd


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    snapshot = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = (df.groupby("CustomerID")
             .agg(Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
                  Frequency=("InvoiceNo", "nunique"),
                  Monetary=("Revenue", "sum"))
             .reset_index())
    # rank(method="first") avoids qcut errors when many customers share the same value
    rfm["R"] = pd.qcut(rfm["Recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M"] = pd.qcut(rfm["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_Score"] = rfm["R"].astype(str) + rfm["F"].astype(str) + rfm["M"].astype(str)
    rfm["Segment"] = rfm.apply(_segment, axis=1)
    return rfm


def _segment(row) -> str:
    r, f = row["R"], row["F"]
    if r >= 4 and f >= 4: return "Champions"
    if r >= 3 and f >= 3: return "Loyal Customers"
    if r >= 4:            return "Recent Customers"
    if r == 3:            return "Promising"
    if f >= 4:            return "Can't Lose Them"
    if f == 3:            return "At Risk"
    if r == 2:            return "Hibernating"
    return "Lost"


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    s = (rfm.groupby("Segment")
            .agg(Customers=("CustomerID", "count"),
                 AvgRecency=("Recency", "mean"),
                 AvgFrequency=("Frequency", "mean"),
                 AvgMonetary=("Monetary", "mean"),
                 TotalRevenue=("Monetary", "sum"))
            .round(1))
    s["PctCustomers"] = (s["Customers"] / s["Customers"].sum() * 100).round(1)
    s["PctRevenue"] = (s["TotalRevenue"] / s["TotalRevenue"].sum() * 100).round(1)
    return s.sort_values("TotalRevenue", ascending=False)
