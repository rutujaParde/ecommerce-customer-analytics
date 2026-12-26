"""Streamlit dashboard.  Run:  streamlit run app.py   (after python run_pipeline.py)"""
from pathlib import Path
import pandas as pd
import streamlit as st

T = Path(__file__).parent / "outputs" / "tables"
F = Path(__file__).parent / "outputs" / "figures"

st.set_page_config(page_title="E-Commerce Customer Analytics", layout="wide")
st.title("E-Commerce Customer Segmentation & Sales Analytics")

if not (T / "rfm_customers.csv").exists():
    st.error("Run `python run_pipeline.py` first to generate the outputs.")
    st.stop()

rfm = pd.read_csv(T / "rfm_customers.csv")
seg = pd.read_csv(T / "rfm_segment_summary.csv", index_col=0)
rev = pd.read_csv(T / "monthly_revenue.csv", index_col=0, parse_dates=True)
fc = pd.read_csv(T / "forecast.csv", index_col=0, parse_dates=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(rfm):,}")
c2.metric("Total revenue", f"{rfm['Monetary'].sum():,.0f}")
c3.metric("Avg orders / customer", f"{rfm['Frequency'].mean():.1f}")
c4.metric("Champions' revenue share", f"{seg.loc['Champions', 'PctRevenue']:.0f}%" if "Champions" in seg.index else "-")

tab1, tab2, tab3, tab4 = st.tabs(["RFM segments", "Clusters", "Retention", "Forecast"])

with tab1:
    choice = st.multiselect("Filter segments", sorted(rfm["Segment"].unique()), default=sorted(rfm["Segment"].unique()))
    sub = rfm[rfm["Segment"].isin(choice)]
    st.dataframe(seg.loc[[s for s in seg.index if s in choice]])
    st.bar_chart(seg.loc[[s for s in seg.index if s in choice], ["PctCustomers", "PctRevenue"]])
    st.download_button("Download selected customers (CSV)", sub.to_csv(index=False), "customers_selected.csv")
with tab2:
    st.dataframe(pd.read_csv(T / "cluster_profile.csv"))
    st.image(str(F / "07_kmeans_clusters.png"))
with tab3:
    st.image(str(F / "08_cohort_retention.png"))
with tab4:
    st.line_chart(pd.concat([rev["Revenue"].rename("Actual"), fc["forecast"].rename("Forecast")], axis=1))
    st.caption("Forecast: Holt-Winters exponential smoothing, 3 months ahead.")
