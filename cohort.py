"""Step 5: monthly cohort retention."""
import pandas as pd


def cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["CustomerID", "InvoiceDate"]].copy()
    d["OrderMonth"] = d["InvoiceDate"].dt.to_period("M")
    first = d.groupby("CustomerID")["InvoiceDate"].transform("min").dt.to_period("M")
    d["CohortMonth"] = first
    d["CohortIndex"] = ((d["OrderMonth"].dt.year - d["CohortMonth"].dt.year) * 12
                        + (d["OrderMonth"].dt.month - d["CohortMonth"].dt.month))
    counts = (d.groupby(["CohortMonth", "CohortIndex"])["CustomerID"].nunique().unstack(fill_value=0))
    retention = counts.divide(counts[0], axis=0).round(3) * 100
    # months that have not happened yet are "not observable", not "0% retention" -> blank them out
    last = d["OrderMonth"].max()
    months_observable = [(last.year - c.year) * 12 + (last.month - c.month) for c in retention.index]
    for idx, maxi in zip(retention.index, months_observable):
        retention.loc[idx, retention.columns > maxi] = float("nan")
    retention.index = retention.index.astype(str)
    return retention
