"""All charts live here; each function saves a PNG into outputs/figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

FIG = Path(__file__).resolve().parents[1] / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
BLUE = "#2563eb"


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def monthly_revenue(df):
    m = df.set_index("InvoiceDate").resample("MS").agg(Revenue=("Revenue", "sum"), Orders=("InvoiceNo", "nunique"))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(m.index, m["Revenue"], marker="o", color=BLUE)
    ax.set(title="Monthly Revenue (note the Q4 peak)", xlabel="", ylabel="Revenue")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x/1000:,.0f}K")
    _save(fig, "01_monthly_revenue.png")


def top_products(df, n=10):
    t = df.groupby("Description")["Revenue"].sum().nlargest(n).sort_values()
    fig, ax = plt.subplots(figsize=(10, 5))
    t.plot.barh(ax=ax, color=BLUE)
    ax.set(title=f"Top {n} Products by Revenue", xlabel="Revenue", ylabel="")
    _save(fig, "02_top_products.png")


def country_sales(df, n=10):
    t = df.groupby("Country")["Revenue"].sum().nlargest(n).sort_values()
    fig, ax = plt.subplots(figsize=(10, 5))
    t.plot.barh(ax=ax, color="#0ea5e9")
    ax.set_xscale("log")
    ax.set(title=f"Top {n} Countries by Revenue (log scale)", xlabel="Revenue (log)", ylabel="")
    _save(fig, "03_country_revenue.png")


def weekday_hour_heatmap(df):
    d = df.drop_duplicates("InvoiceNo").copy()
    d["Weekday"] = d["InvoiceDate"].dt.day_name()
    d["Hour"] = d["InvoiceDate"].dt.hour
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pv = d.pivot_table(index="Weekday", columns="Hour", values="InvoiceNo", aggfunc="count").reindex(order)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(pv, cmap="Blues", ax=ax, cbar_kws={"label": "Orders"})
    ax.set(title="When do customers order? (orders by weekday & hour)", xlabel="Hour of day", ylabel="")
    _save(fig, "04_weekday_hour_heatmap.png")


def rfm_segments(summary):
    s = summary.sort_values("PctRevenue")
    fig, ax = plt.subplots(figsize=(10, 5))
    y = range(len(s))
    ax.barh([i + 0.2 for i in y], s["PctRevenue"], height=0.4, label="% of revenue", color=BLUE)
    ax.barh([i - 0.2 for i in y], s["PctCustomers"], height=0.4, label="% of customers", color="#f59e0b")
    ax.set_yticks(list(y)); ax.set_yticklabels(s.index)
    ax.set(title="RFM Segments: share of customers vs share of revenue", xlabel="%")
    ax.legend()
    _save(fig, "05_rfm_segments.png")


def elbow(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(metrics["k"], metrics["inertia"], marker="o", color=BLUE)
    axes[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")
    axes[1].plot(metrics["k"], metrics["silhouette"], marker="o", color="#10b981")
    axes[1].set(title="Silhouette score", xlabel="k", ylabel="Score")
    _save(fig, "06_kmeans_k_selection.png")


def clusters(rfm):
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="ClusterName", alpha=.6, s=25, ax=ax)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(title="K-Means customer clusters (log-log)")
    _save(fig, "07_kmeans_clusters.png")


def cohort_heatmap(retention):
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(retention.iloc[:, :13], annot=True, fmt=".0f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "% of cohort still ordering"})
    ax.set(title="Monthly cohort retention (%)", xlabel="Months since first purchase", ylabel="Cohort (first order month)")
    _save(fig, "08_cohort_retention.png")


def forecast(history, fc):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(history.index, history.values, marker="o", color=BLUE, label="Actual")
    ax.plot(fc.index, fc["forecast"], marker="o", linestyle="--", color="#ef4444", label="Forecast")
    ax.fill_between(fc.index, fc["lower"], fc["upper"], color="#ef4444", alpha=.15, label="95% interval")
    ax.set(title="Revenue forecast - next 3 months")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x/1000:,.0f}K")
    ax.legend()
    _save(fig, "09_revenue_forecast.png")
