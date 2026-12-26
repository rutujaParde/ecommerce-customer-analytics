"""
Run the whole project end-to-end:

    python run_pipeline.py                         # uses synthetic demo data
    python run_pipeline.py --data data/online_retail_II.xlsx   # real UCI data
"""
import argparse
from pathlib import Path

from src import cleaning, rfm as rfm_mod, clustering, cohort, forecast, plots

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def main(data_path: str, k: int):
    print("1/6 Loading & cleaning ...")
    raw = cleaning.load_raw(data_path)
    df, report = cleaning.clean(raw)
    for key, val in report.items():
        print(f"    {key}: {val:,}")
    cust = cleaning.customers_only(df)

    print("2/6 EDA charts ...")
    plots.monthly_revenue(df); plots.top_products(df); plots.country_sales(df); plots.weekday_hour_heatmap(df)

    print("3/6 RFM segmentation ...")
    rfm = rfm_mod.compute_rfm(cust)
    seg = rfm_mod.segment_summary(rfm)
    plots.rfm_segments(seg)
    print(seg[["Customers", "PctCustomers", "PctRevenue"]].to_string())

    print("4/6 K-Means clustering ...")
    metrics = clustering.evaluate_k(rfm)
    plots.elbow(metrics)
    rfm, profile = clustering.fit_clusters(rfm, k=k)
    plots.clusters(rfm)
    print(profile.to_string())

    print("5/6 Cohort retention ...")
    retention = cohort.cohort_retention(cust)
    plots.cohort_heatmap(retention)

    print("6/6 Forecast ...")
    history, fc, mape = forecast.forecast_revenue(df)
    plots.forecast(history, fc)

    # ---- save tables (the Streamlit app reads these) ----
    rfm.to_csv(TABLES / "rfm_customers.csv", index=False)
    seg.to_csv(TABLES / "rfm_segment_summary.csv")
    profile.to_csv(TABLES / "cluster_profile.csv")
    retention.to_csv(TABLES / "cohort_retention.csv")
    history.rename("Revenue").to_csv(TABLES / "monthly_revenue.csv")
    fc.to_csv(TABLES / "forecast.csv")
    metrics.to_csv(TABLES / "kmeans_metrics.csv", index=False)

    write_insights(report, df, cust, seg, profile, retention, fc, mape, metrics, k)
    print("\nDone. See outputs/insights.md for numbers to quote in your README / resume.")


def write_insights(report, df, cust, seg, profile, retention, fc, mape, metrics, k):
    total = df["Revenue"].sum()
    champs = seg.loc["Champions"] if "Champions" in seg.index else None
    top20 = cust.groupby("CustomerID")["Revenue"].sum().sort_values(ascending=False)
    top20_share = top20.head(int(len(top20) * 0.2)).sum() / top20.sum() * 100
    risk = seg.loc[[s for s in ["At Risk", "Can't Lose Them", "Hibernating"] if s in seg.index]]
    m1 = retention[1].mean() if 1 in retention.columns else float("nan")
    m3 = retention[3].mean() if 3 in retention.columns else float("nan")
    best_k = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])
    q4 = df[df["InvoiceDate"].dt.month.isin([10, 11, 12])]["Revenue"].sum() / total * 100
    lines = [
        "# Auto-generated insights (quote these in your README / resume)\n",
        f"- Transactions analysed (after cleaning): **{report['clean_rows']:,}** (from {report['raw_rows']:,} raw rows)",
        f"- Total revenue: **{total:,.0f}** | Unique customers (with ID): **{cust['CustomerID'].nunique():,}**",
        f"- Missing Customer ID: **{report['missing_customer_id_pct']}%** of rows (guest checkouts) - excluded from customer-level analysis",
        f"- Top 20% of customers generate **{top20_share:.1f}%** of customer revenue",
    ]
    if champs is not None:
        lines.append(f"- Champions: **{champs['PctCustomers']}%** of customers -> **{champs['PctRevenue']}%** of revenue")
    lines += [
        f"- At-risk groups (At Risk + Can't Lose Them + Hibernating): **{risk['Customers'].sum():,} customers**, "
        f"**{risk['PctRevenue'].sum():.1f}%** of revenue -> win-back campaign target",
        f"- Average retention: **{m1:.1f}%** after 1 month, **{m3:.1f}%** after 3 months",
        f"- Q4 (Oct-Dec) accounts for **{q4:.1f}%** of total revenue -> plan inventory and marketing early",
        f"- K-Means: silhouette is highest at k={best_k}; k={k} was used for business interpretability",
        f"- Forecast back-test MAPE (last 3 months held out): **{mape:.1f}%**",
        f"- Forecast next 3 months total: **{fc['forecast'].sum():,.0f}**",
    ]
    (ROOT / "outputs" / "insights.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "online_retail_synthetic.csv"))
    ap.add_argument("--k", type=int, default=4, help="number of K-Means clusters")
    a = ap.parse_args()
    main(a.data, a.k)
