:::writing{variant="document" id="63821"}
# E-Commerce Customer Segmentation & Sales Analytics

**Live Dashboard:** [Open E-Commerce Analytics Dashboard](https://ecommerce-customer-analytics-mv3rsjd3dufbxeldowwaja.streamlit.app)

## Project Overview

This project analyses e-commerce customer purchasing behaviour using Python and data analytics techniques. It provides an interactive Streamlit dashboard to explore customer segmentation, sales performance, customer retention and revenue forecasting.

## Dashboard Preview

![E-Commerce Customer Analytics Dashboard](dashboard_screenshot.png)

**Note:** This project uses synthetic (generated) e-commerce data for demonstration and learning purposes. The findings do not represent actual business performance.

## Objectives

- Analyse customer purchasing behaviour.
- Segment customers using RFM analysis.
- Apply K-Means clustering.
- Analyse customer retention and purchasing trends.
- Forecast future revenue.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## Dashboard Features

1. **RFM Segmentation:** Classifies customers based on Recency, Frequency and Monetary value.
2. **Customer Clustering:** Groups customers using K-Means.
3. **Cohort Retention:** Examines customer retention patterns.
4. **Revenue Forecasting:** Estimates future revenue using historical trends.

## Key Findings

Based on the synthetic demonstration dataset:

- Analysed 3,500 customers.
- Champions represented approximately 25.8% of customers.
- Champions contributed approximately 66.7% of customer revenue.
- Average purchase frequency was approximately 3.4 orders per customer.

These are generated-data results, not verified real-world business findings.

## How to Run Locally

```bash
pip install -r requirements.txt
python run_pipeline.py
streamlit run app.py
```

## Live Demo

(https://ecommerce-customer-analytics-mv3rsjd3dufbxeldowwaja.streamlit.app)
:::
