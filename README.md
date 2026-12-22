# Option Price Forecasting: OLS vs Black-Scholes NLS

**Does financial theory beat a simple regression?** A rolling-window forecasting test on 12 option series in Python.

**[◆ Project page](https://lucasle68-git.github.io/OLS-vs-NLS-rolling-forecast/)** · **[Notebook](Tutorial5.ipynb)** · **[Results for all 12 series](results_all_series.csv)**

## At a Glance

| | |
|---|---|
| **Problem** | When forecasting an option's price one day ahead, is it better to learn from data alone or to start from pricing theory? |
| **What I built** | A linear regression (7 parameters), a Black-Scholes model fitted by nonlinear least squares (3 parameters) and a rolling test with 649 forecasts per series. |
| **Result** | Black-Scholes has the lower error on 11 of 12 series and 11% lower error overall. The gain ranges from almost nothing to 72%. |
| **What I learned** | Theory helps most where the relationship bends. The simplest benchmark, the option's payoff today, beats both models. |
| **Tools** | Python, pandas, NumPy, statsmodels, SciPy, Matplotlib |

## Method

1. **Rolling window.** Train on the last 250 observations (about one trading year), forecast the next one, move forward, repeat. No model sees future data.
2. **OLS.** Linear regression on price, strike, time to maturity, interest rate, log-moneyness and the square root of maturity.
3. **Black-Scholes NLS.** Own vectorised pricing function, including the expired case. Intercept, scale and volatility are estimated with `scipy.optimize.least_squares` under bounds.
4. **Benchmark.** The payoff today, `max(S - K, 0)`.

## Results

| Total squared error | OLS | Black-Scholes | Payoff benchmark |
|---|---:|---:|---:|
| Series S01 (notebook) | 801 | 234 | 194 |
| All 12 series | 42,061 | 37,479 | **35,543** |

- **Theory helps where the relationship bends.** The error falls by 43% to 72% on S01, S05, S06 and S12, where the option hovers around zero value.
- **It adds little where the relationship is nearly straight.** The gain is 1% to 3% on S02, S03, S07 and S08, where the option is always worth a lot.
- **A simple benchmark matters.** The payoff alone is better than Black-Scholes on 11 of 12 series.

![Cumulative squared error, series S01](fig3_cumulative_se.png)

## Limitations

1. **99% of test days fall after the option has expired** (7,724 of 7,788). The test mostly measures which model knows the payoff rule, not which prices live options best. The next version should forecast only while options are live.
2. **The parameter count overstates the difference.** Strike and interest rate never change within a series, and time to maturity stops changing after expiry, so fewer OLS coefficients are active than the 7 on paper.
3. **Course data, not market data.** The dataset was supplied for the module. There are no trading costs, and Black-Scholes assumes constant volatility.

## How to Run

```bash
pip install numpy pandas matplotlib statsmodels scipy
jupyter notebook Tutorial5.ipynb     # series S01, with charts
python run_all_series.py             # all 12 series, about 2 minutes
```

## Repository Structure

```
OLS-vs-NLS-rolling-forecast/
├── Tutorial5.ipynb            # models, rolling test and charts for series S01
├── run_all_series.py          # same test on all 12 series, plus the benchmark
├── results_all_series.csv     # output of run_all_series.py
├── forecasting_dataset.csv    # 12 series, 899 daily observations each
├── fig1-3 .png                # notebook charts
└── docs/                      # project page (GitHub Pages)
```

## About

Built for ACCFIN5246 Data Science and Machine Learning in Finance, MSc Business Analytics, University of Glasgow.

**Lucas Le** · [LinkedIn](https://www.linkedin.com/in/lucasle68/) · [GitHub](https://github.com/lucasle68-git)
