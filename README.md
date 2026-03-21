# Option Price Forecasting: OLS vs Black-Scholes NLS

A comparative study of **linear statistical models** versus **theory-driven nonlinear models** for forecasting option prices using rolling-window out-of-sample evaluation.

## The Problem

Can a simple linear regression outperform a model grounded in financial theory when forecasting option prices? This project puts two fundamentally different approaches head-to-head:

- **OLS (Ordinary Least Squares):** A data-driven linear model with 7 free parameters — lets the data decide everything.
- **NLS (Nonlinear Least Squares with Black-Scholes):** A structural model that embeds the Black-Scholes option pricing formula, estimating only 3 parameters (intercept, scale, and implied volatility).

## Key Findings

| Metric | OLS | NLS (Black-Scholes) |
|--------|-----|---------------------|
| Parameters | 7 | 3 |
| Cumulative Squared Error | ~800 | ~240 |
| Forecast Stability | Poor (high variance) | Strong (theory-anchored) |

**The NLS model outperforms OLS by over 3x in out-of-sample forecasting accuracy.** The structural constraints from Black-Scholes act as a regularizer — fewer parameters, less overfitting, better generalization.

## Visualizations

### Actual vs Predicted Prices
![Actual vs Predicted](fig1_actual_vs_predicted.png)

### Squared Forecast Errors
![Squared Errors](fig2_squared_errors.png)

### Cumulative Squared Errors
![Cumulative SE](fig3_cumulative_se.png)

## Methodology

1. **Rolling Window Forecasting** (W=250, ≈1 trading year): Train on the most recent 250 observations, forecast one step ahead, roll forward — 649 out-of-sample predictions per series.

2. **Black-Scholes Implementation:** Custom vectorized BS pricing function with edge-case handling for expired options (τ=0). Parameters estimated via `scipy.optimize.least_squares` with economically motivated bounds.

3. **Evaluation:** One-step-ahead squared errors and cumulative squared errors to assess real-time forecasting performance.

## Technical Skills Demonstrated

- **Statistical Modeling:** OLS regression, Nonlinear Least Squares estimation
- **Financial Theory:** Black-Scholes option pricing, implied volatility estimation
- **Time Series Forecasting:** Rolling-window out-of-sample evaluation
- **Numerical Optimization:** Bounded nonlinear optimization with `scipy`
- **Python:** NumPy, pandas, statsmodels, SciPy, Matplotlib

## Dataset

12 option series (S01–S12) with 899 daily observations each (Jan 2015 – Jun 2018), containing underlying price, strike, time-to-maturity, risk-free rate, moneyness, and realized next-period option prices.

## How to Run

```bash
pip install numpy pandas matplotlib statsmodels scipy
jupyter notebook Tutorial5.ipynb
```

## Takeaway

> More parameters ≠ better forecasts. When reliable economic theory exists, embedding structural knowledge into models reduces overfitting and produces more robust out-of-sample predictions — a principle that extends well beyond option pricing.

---

*Built as part of the Data Science and Machine Learning in Finance course (ACCFIN5246) at the University of Glasgow, Adam Smith Business School.*
