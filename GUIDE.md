# Step-by-step guide (for you, not for recruiters)

## Step 1 - Set up
1. Install Python 3.10+ and VS Code (or use Jupyter).
2. Unzip the project, open the folder in VS Code.
3. Terminal:  `python -m venv venv`  then activate it
   (Windows: `venv\Scripts\activate`, Mac/Linux: `source venv/bin/activate`)
4. `pip install -r requirements.txt`

## Step 2 - Run it with the demo data
`python run_pipeline.py` creates all charts in `outputs/figures/`, tables in `outputs/tables/`
and a summary in `outputs/insights.md`.
The demo file `data/online_retail_synthetic.csv` is SYNTHETIC (computer-generated) so you can test the code.
Do NOT quote its numbers on your resume.

## Step 3 - Switch to the REAL dataset (most important)
1. Download "Online Retail II" from https://archive.ics.uci.edu/dataset/502/online+retail+ii
   (or search "Online Retail II UCI" on Kaggle).
2. Put `online_retail_II.xlsx` in the `data/` folder.
3. Run: `python run_pipeline.py --data data/online_retail_II.xlsx`
   (reading the Excel file takes 1-2 minutes).
4. Open `outputs/insights.md`. These are YOUR real numbers.

## Step 4 - Understand every part (so you can answer interview questions)
| File | What it does | Be ready to explain |
|---|---|---|
| src/cleaning.py | removes duplicates, cancellations, bad rows | why cancelled invoices start with "C"; why missing Customer IDs are excluded from customer analysis |
| src/rfm.py | scores Recency/Frequency/Monetary 1-5 | why quintiles; how segments are defined |
| src/clustering.py | K-Means on log-scaled RFM | why log + scaling; elbow vs silhouette |
| src/cohort.py | retention by first-purchase month | how to read the heatmap |
| src/forecast.py | Holt-Winters forecast + back-test | what MAPE means; limitations |
| app.py | Streamlit dashboard | how to deploy |

## Step 5 - Make it yours
- Open `notebooks/customer_analytics.ipynb`, change DATA to the real file path, Run All, and write your own "So what?" lines.
- Change one thing (e.g. k=5, a different segment rule). Interviewers like seeing your own decision.

## Step 6 - Publish on GitHub
```
git init
git add .
git commit -m "E-commerce customer segmentation and sales analytics"
git branch -M main
git remote add origin https://github.com/<your-username>/ecommerce-customer-analytics.git
git push -u origin main
```
Add repo topics: python, data-analysis, rfm-analysis, customer-segmentation, streamlit.

## Step 7 - Deploy the dashboard (free)
1. Run the pipeline on real data and commit the `outputs/` folder.
2. Go to https://share.streamlit.io, sign in with GitHub, pick the repo, main file = `app.py`.
3. Paste the live link into README.md and your resume.

## Step 8 - Update your resume
Under PROJECTS add (use YOUR real numbers from outputs/insights.md):

**E-Commerce Customer Segmentation & Sales Analytics | GitHub | Live App**
- Cleaned and analysed [N]+ retail transactions in Python (Pandas, NumPy, Seaborn), removing duplicates, cancellations and outliers.
- Built RFM and K-Means segmentation; found Champions ([X]% of customers) drive [Y]% of revenue.
- Performed cohort retention analysis and a 3-month Holt-Winters sales forecast (MAPE [Z]%).
- Built a Streamlit dashboard with segment filters and recommendations for win-back campaigns.
Technologies: Python, Pandas, Scikit-learn, Statsmodels, Seaborn, Streamlit

Also add to Skills > Programming: Python (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Statsmodels, Streamlit)

## Interview questions to prepare
1. What is RFM and why use it?  2. Why log-transform before K-Means?  3. How did you pick k?
4. What does the cohort heatmap show?  5. How did you validate the forecast?
6. What would you do next?  7. What did you do with missing Customer IDs and why?
