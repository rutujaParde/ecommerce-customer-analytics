# E-Commerce Customer Segmentation & Sales Analytics (Python)

> End-to-end analysis of online retail transactions: data cleaning, EDA, **RFM segmentation**, **K-Means clustering**, **cohort retention** and a **3-month revenue forecast**, with an interactive Streamlit dashboard.

**Live demo:** _add your Streamlit Cloud link here_

## Business problem
An online retailer wants to know **who its best customers are, who is about to churn, and how much revenue to expect next quarter**, so marketing and inventory teams can act.

## Dataset
[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): about 1M transactions from a UK online gift retailer (Dec 2009 - Dec 2011).
_(Replace this line with your real row counts after running on the real data.)_

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Statsmodels, Streamlit, Jupyter

## Project structure
```
├── data/                  # raw data (real dataset is git-ignored, see below)
├── notebooks/             # narrative notebook with findings
├── src/                   # reusable modules: cleaning, rfm, clustering, cohort, forecast, plots
├── outputs/               # generated charts, tables and insights.md
├── run_pipeline.py        # runs everything end to end
├── app.py                 # Streamlit dashboard
└── requirements.txt
```

## Approach
1. **Cleaning**: removed duplicates, cancelled invoices, fee/postage rows, invalid prices/quantities and extreme outliers. Rows with no Customer ID are kept for sales analysis but excluded from customer-level analysis.
2. **EDA**: revenue trend and seasonality, top products, country mix, order timing.
3. **RFM**: customers scored 1-5 on Recency, Frequency and Monetary value, then mapped to segments (Champions, Loyal, At Risk, Lost, ...).
4. **K-Means**: clustering on log-scaled RFM; k chosen using the elbow method and silhouette score, then compared with the RFM segments.
5. **Cohort analysis**: monthly retention heatmap by first-purchase month.
6. **Forecast**: Holt-Winters model for the next 3 months, validated on a 3-month hold-out (MAPE reported).

## Key findings
_Fill this in from `outputs/insights.md` after running on the real data. Example format:_
- Champions are **X%** of customers but generate **Y%** of revenue.
- **Z%** of revenue sits with At-Risk / Can't-Lose-Them customers, which makes them the win-back target.
- Retention falls from 100% to **A%** after month 1, so the first 30 days matter most.
- Q4 contributes **B%** of revenue; the forecast back-test MAPE is **C%**.

## Business recommendations
1. Win-back email/offer campaign for At-Risk and Can't-Lose-Them customers.
2. Loyalty/VIP programme for Champions.
3. Post-purchase follow-up inside 30 days to improve early retention.
4. Build inventory and ad budgets ahead of Q4.

## Charts
![Monthly revenue](outputs/figures/01_monthly_revenue.png)
![RFM segments](outputs/figures/05_rfm_segments.png)
![Cohort retention](outputs/figures/08_cohort_retention.png)
![Forecast](outputs/figures/09_revenue_forecast.png)

## How to run
```bash
git clone <your-repo-url> && cd ecommerce-customer-analytics
pip install -r requirements.txt

# download online_retail_II.xlsx from UCI/Kaggle into data/
python run_pipeline.py --data data/online_retail_II.xlsx
streamlit run app.py
```

## Limitations and next steps
- Guest checkouts (no Customer ID) can't be tied to customers.
- Forecast uses a simple seasonal model; next step is Prophet/SARIMA with promotions data.
- Add customer lifetime value (CLV) prediction and churn modelling.
