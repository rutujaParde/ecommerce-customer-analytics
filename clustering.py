"""Step 4: K-Means customer clustering on log-scaled RFM, compared with rule-based RFM segments."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Recency", "Frequency", "Monetary"]


def _scaled(rfm):
    # RFM values are heavily right-skewed -> log transform, then standardise
    return StandardScaler().fit_transform(np.log1p(rfm[FEATURES]))


def evaluate_k(rfm: pd.DataFrame, k_range=range(2, 9)) -> pd.DataFrame:
    X = _scaled(rfm)
    out = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=min(3000, len(X)), random_state=42)
        out.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(out)


def fit_clusters(rfm: pd.DataFrame, k: int = 4):
    X = _scaled(rfm)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rfm = rfm.copy()
    rfm["Cluster"] = km.labels_
    # name clusters by ascending average spend so the labels are meaningful
    order = rfm.groupby("Cluster")["Monetary"].mean().sort_values().index
    names = ["Low Value", "Developing", "High Value", "VIP"] if k == 4 else [f"Tier {i+1}" for i in range(k)]
    rfm["ClusterName"] = rfm["Cluster"].map({c: names[i] for i, c in enumerate(order)})
    profile = rfm.groupby("ClusterName")[FEATURES + ["CustomerID"]].agg(
        {"Recency": "mean", "Frequency": "mean", "Monetary": "mean", "CustomerID": "count"}).round(1)
    profile = profile.rename(columns={"CustomerID": "Customers"}).sort_values("Monetary")
    return rfm, profile
