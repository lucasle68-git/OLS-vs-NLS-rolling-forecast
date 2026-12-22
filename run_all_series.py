"""Rolling-window comparison of OLS and Black-Scholes NLS on all 12 option series.

Extends Tutorial5.ipynb, which reports series S01 only. Same models, same 250-day
window. Adds one benchmark: the option's payoff today, max(S - K, 0).

Run:     python run_all_series.py       (about 2 minutes)
Output:  results_all_series.csv
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import least_squares
from scipy.stats import norm

# Strike and rate are constant within a series, and time to maturity is constant
# after expiry, so the OLS design matrix is often rank-deficient. statsmodels
# handles this with a pseudo-inverse; the repeated warning is silenced here.
warnings.filterwarnings("ignore")

WINDOW = 250
FEATURES = ["S", "K", "tau", "r", "log_moneyness", "sqrt_tau"]


def bs_call(S, K, tau, r, sigma):
    """Black-Scholes call price; equals the payoff once the option has expired."""
    price = np.maximum(S - K, 0.0)
    live = tau > 1e-10
    if live.any():
        s, k, t, rate = S[live], K[live], tau[live], r[live]
        d1 = (np.log(s / k) + (rate + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
        d2 = d1 - sigma * np.sqrt(t)
        price[live] = s * norm.cdf(d1) - k * np.exp(-rate * t) * norm.cdf(d2)
    return price


def predict_ols(train, test):
    X = sm.add_constant(train[FEATURES].to_numpy(float), has_constant="add")
    x = sm.add_constant(test[FEATURES].to_numpy(float), has_constant="add")
    return sm.OLS(train["y_lead"].to_numpy(float), X).fit().predict(x)[0]


def predict_nls(train, test):
    cols = ["S", "K", "tau", "r"]
    tr = [train[c].to_numpy(float) for c in cols]
    te = [test[c].to_numpy(float) for c in cols]
    y = train["y_lead"].to_numpy(float)
    start = [np.mean(y - bs_call(*tr, 0.20)), 1.0, 0.20]
    fit = least_squares(
        lambda p: y - (p[0] + p[1] * bs_call(*tr, p[2])),
        x0=start, bounds=([-1e3, 0.0, 1e-4], [1e3, 10.0, 3.0]), max_nfev=8000,
    )
    a0, a1, sigma = fit.x
    return (a0 + a1 * bs_call(*te, sigma))[0]


def run_series(d):
    d = d.sort_values("date").reset_index(drop=True)
    rows = []
    for t in range(WINDOW, len(d)):
        train, test = d.iloc[t - WINDOW:t], d.iloc[[t]]
        now = d.loc[t]
        rows.append((now["date"], now["tau"], now["y_lead"], predict_ols(train, test),
                     predict_nls(train, test), max(now["S"] - now["K"], 0.0)))
    return pd.DataFrame(rows, columns=["date", "tau", "actual", "ols", "nls", "payoff"])


def main():
    df = pd.read_csv("forecasting_dataset.csv", parse_dates=["date"])
    summary = []
    for name, d in df.groupby("series"):
        o = run_series(d)
        sse = {m: ((o["actual"] - o[m]) ** 2).sum() for m in ("ols", "nls", "payoff")}
        summary.append({
            "series": name, "test_days": len(o),
            "days_after_expiry": int((o["tau"] <= 1e-10).sum()),
            "sse_ols": sse["ols"], "sse_nls": sse["nls"], "sse_payoff_benchmark": sse["payoff"],
            "nls_error_reduction_pct": 100 * (1 - sse["nls"] / sse["ols"]),
            "days_ols_negative": int((o["ols"] < 0).sum()),
            "days_nls_negative": int((o["nls"] < 0).sum()),
        })
        print(name, "done", flush=True)
    out = pd.DataFrame(summary).round(2)
    out.to_csv("results_all_series.csv", index=False)
    print(out.to_string(index=False))
    t = out.sum(numeric_only=True)
    print(f"\nAll series: OLS {t.sse_ols:,.0f} | NLS {t.sse_nls:,.0f} | payoff {t.sse_payoff_benchmark:,.0f}")


if __name__ == "__main__":
    main()
