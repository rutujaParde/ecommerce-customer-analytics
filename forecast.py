"""Step 6: 3-month revenue forecast (Holt-Winters) with a hold-out back-test."""
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def monthly_revenue(df: pd.DataFrame) -> pd.Series:
    s = df.set_index("InvoiceDate")["Revenue"].resample("MS").sum()
    return s


def _model(y, seasonal):
    return ExponentialSmoothing(y, trend="add", seasonal="add" if seasonal else None,
                                seasonal_periods=12 if seasonal else None,
                                initialization_method="estimated").fit()


def forecast_revenue(df: pd.DataFrame, horizon: int = 3, holdout: int = 3):
    y = monthly_revenue(df)
    seasonal = len(y) >= 24
    # back-test: hide the last `holdout` months, predict them, measure error
    train, test = y.iloc[:-holdout], y.iloc[-holdout:]
    bt = _model(train, seasonal and len(train) >= 24).forecast(holdout)
    mape = float(np.mean(np.abs((test.values - bt.values) / test.values)) * 100)
    # final model on all data
    fit = _model(y, seasonal)
    fc = fit.forecast(horizon)
    resid_sd = float(np.std(fit.resid, ddof=1))
    fc_df = pd.DataFrame({"forecast": fc, "lower": fc - 1.96 * resid_sd, "upper": fc + 1.96 * resid_sd})
    return y, fc_df, mape
