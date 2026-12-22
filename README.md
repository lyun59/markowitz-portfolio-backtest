# Walk-Forward Markowitz Portfolios on Nine US Stocks

[![ci](https://github.com/lyun59/markowitz-portfolio-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/lyun59/markowitz-portfolio-backtest/actions/workflows/ci.yml)

Quarterly mean–variance portfolios of nine US stocks (NVDA, PLTR, TSM, AAPL, PYPL, KO, JNJ, BRK-B, COP), April 2020 – December 2026. At each quarter end:

1. estimate mean returns and covariances on the previous six months;
2. form three long-only portfolios: minimum variance (**MinVar**), mean–variance with a 30% cap per stock (**Markowitz++**), and **equal weight**;
3. hold them for the next quarter.

On top of these, a trend overlay (**Hybrid**) holds Markowitz++ while an equal-weight index is above its 120-day moving average, and MinVar otherwise. Four Monte Carlo models project the portfolio six months ahead.

This started as a final project for Mathematical Finance at NTHU (fall 2025). Here I reproduce every number that notebook printed, fix its problems one at a time, and measure what each fix does. Then I rebuild the backtest, run it once on a 2026 holdout the notebook never saw, and backtest its risk models day by day. The headline does not survive:

1. **As submitted:** a Sharpe ratio of 1.26 for Markowitz++ against 1.07 for equal weight (January 2021 – December 2025). The notebook's final result was the Hybrid, at 1.17.
2. **Four fixes all but close the gap.** The fixes: restore the three quarters lost to a global `dropna`, measure the Sharpe ratio against the T-bill, hold quarterly instead of rebalancing daily, and charge 10 bp per dollar traded. Markowitz++ then scores 1.40 and equal weight 1.36. The difference, 0.04, has a 95% confidence interval of [−0.46, 0.56].
3. **On the 2026 holdout,** run once with every choice the notebook made:

   | Portfolio | Return |
   |---|---:|
   | MinVar | +21.5% |
   | Equal weight | +20.0% |
   | S&P 500 (SPY) | +7.0% |
   | Markowitz++ | −2.7% |
   | Hybrid | −17.6% |
4. **The trend overlay never helps.** None of 24 moving-average windows beats plain Markowitz++, in the development sample or in the holdout. The notebook had picked MA120 from three windows on the same data it reported.
5. **Risk models.** The notebook's four Monte Carlo models agree within 1.1 points because they share one input: 52 days of returns. Backtested daily over 1,689 days, the constant-volatility normal VaR fails at 99% for all three portfolios. Only GARCH with Student-t errors passes the coverage tests for all three, at both 95% and 99%.

<p align="center"><img src="reports/figures/notebook_fixes.png" width="88%"></p>

## Results at a glance

**The rebuilt backtest.**
- **Trading:** weights are fitted at each quarter end on the previous six months, then held without rebalancing for one quarter.
- **Costs:** 10 bp per dollar traded, including the first purchase and every switch of the Hybrid.
- **Sharpe ratio:** daily returns in excess of the 3-month T-bill, annualised. The 95% confidence intervals come from a stationary bootstrap.
- **Samples:** the development sample is the data the notebook had. The holdout is every trading day since, run once.

| | MinVar | Markowitz++ | Equal weight | Hybrid (MA120) | SPY |
|---|---:|---:|---:|---:|---:|
| **Development, 1 Apr 2020 – 11 Dec 2025 (1,433 days)** | | | | | |
| Annual return (CAGR) | 14.9% | 47.3% | 35.3% | 34.6% | 20.5% |
| Volatility | 14.1% | 28.7% | 22.0% | 26.1% | 18.0% |
| Sharpe ratio | 0.86 | 1.40 | 1.36 | 1.16 | 0.97 |
| 95% CI | [0.14, 1.61] | [0.71, 2.14] | [0.61, 2.14] | [0.44, 1.89] | [0.26, 1.73] |
| Max drawdown | −16.8% | −27.1% | −27.9% | −31.6% | −24.5% |
| **Holdout, 12 Dec 2025 – 18 Dec 2026 (256 days)** | | | | | |
| Total return | +21.5% | −2.7% | +20.0% | −17.6% | +7.0% |
| Volatility | 11.0% | 25.3% | 15.4% | 21.3% | 15.8% |
| Sharpe ratio | 1.46 | −0.13 | 1.00 | −0.96 | 0.26 |
| 95% CI | [−0.43, 3.42] | [−1.41, 1.62] | [−0.60, 2.83] | [−2.81, 1.46] | [−1.16, 2.06] |
| Max drawdown | −9.7% | −25.8% | −12.0% | −32.5% | −11.6% |

Paired differences in Sharpe ratio, with 95% bootstrap intervals and two-sided p-values:

| | Development | Holdout |
|---|---:|---:|
| Markowitz++ minus equal weight | +0.04 [−0.46, 0.56], p = 0.88 | −1.13 [−2.48, 0.13], p = 0.09 |
| Hybrid minus Markowitz++ | −0.23 [−0.56, 0.09], p = 0.16 | −0.83 [−1.86, 0.06], p = 0.10 |
| Markowitz++ minus SPY | +0.42 [−0.18, 1.01], p = 0.17 | −0.40 [−1.79, 1.00], p = 0.55 |

**Takeaways**

- **Check the sample before the strategy.** The submitted backtest started nine months late, and only a `Skip:` line in the log showed it: a `dropna` over all nine stocks deleted every day before PLTR's first trade. The missing quarters (April – December 2020) were the pandemic rebound. Restoring them lifts equal weight from 1.07 to 1.35 and Markowitz++ from 1.26 to 1.43, and the later fixes halve what is left of the gap.
- **A Sharpe ratio needs an interval.** Over 5.7 years, each Sharpe ratio's 95% interval is about 1.5 wide. The development edge of Markowitz++ over equal weight, 0.04, is far inside the noise.
- **Markowitz++ is a concentrated bet on recent winners.** Each quarter it holds 4–5 stocks, usually three at the 30% cap, chosen by their six-month mean return. Its development edge came from NVDA and PLTR: without those two stocks it trails equal weight (Sharpe 1.02 against 1.06). In the holdout it lost 15.3% in the last quarter alone, with 27% in NVDA when NVDA fell.
- **The trend overlay adds turnover, not protection.** MA120 switches 6.6 times a year, and its drawdown is deeper than plain Markowitz++'s (−31.6% against −27.1%). In the holdout it held MinVar on only 9 days. On those days Markowitz++ gained 24.9%, including 12.1% on 23 November 2026.
- **In the projection, the inputs matter more than the model.** The notebook's four distributions put their 5% quantiles within 1.1 points of each other. Changing the assumed drift from the 252-day mean to zero moves them by 24 points. The realised value after six months, 110.3, falls well inside every version. One outcome cannot rank the models; a daily backtest can.
- **Daily VaR needs fat tails and volatility clustering together.** Each alone fails somewhere. GARCH with t-distributed errors is the only model that passes everywhere. This bears out the notebook's intuition; its own evidence could not test it.

## Contents

1. [Data](#1-data)
2. [Auditing the course notebook](#2-auditing-the-course-notebook)
3. [Rebuilt backtest: method](#3-rebuilt-backtest-method)
4. [Backtest results](#4-backtest-results)
5. [The trend overlay](#5-the-trend-overlay)
6. [Robustness](#6-robustness)
7. [Risk models](#7-risk-models)
8. [From the course notebook to this repository](#8-from-the-course-notebook-to-this-repository)
9. [Limitations and next steps](#9-limitations-and-next-steps)
10. [Repository layout and reproduction](#10-repository-layout-and-reproduction)

## 1. Data

| | |
|---|---|
| Source | Yahoo Finance via `yfinance`: daily closes adjusted for splits and dividends |
| Stocks | NVDA, PLTR, TSM, AAPL, PYPL, KO, JNJ, BRK-B, COP (the notebook's nine) |
| Benchmark | SPY, the S&P 500 ETF, for comparison only |
| Risk-free rate | 13-week T-bill yield (`^IRX`). Each day uses the previous close, divided by 252 |
| Period | 2 January 2019 – 18 December 2026, 2,003 trading days. The notebook's data ended on 11 December 2025 |

- **PLTR listed on 30 September 2020.** The rebuilt backtest admits a stock to a quarter's optimisation only once it has a return on every day of the six-month training window, so PLTR enters on 1 July 2021. The other eight stocks are in from the start.
- **The data is not included,** because Yahoo's terms do not allow redistribution. `make data` downloads it into `data/raw/` and caches it.
- **The universe was chosen with hindsight:** in late 2025, after NVDA and PLTR had risen 28-fold and 20-fold since 2020 (§6, §9).

## 2. Auditing the course notebook

### 2.1 Reproduction

[`src/mvport/legacy.py`](src/mvport/legacy.py) ports the notebook cell by cell. [`scripts/reproduce_notebook.py`](scripts/reproduce_notebook.py) checks it against every number the notebook printed. The notebook's backtest works as follows:
- **Returns:** daily returns of the nine stocks, after `pct_change().dropna()` on the whole table.
- **Windows:** at each quarter end, fit on the previous six months, then hold for the next quarter.
- **Portfolios:**
  - MinVar: minimise w′Σw.
  - Markowitz++: maximise w′μ − 2 w′Σw with 0 ≤ w ≤ 0.3.
  - Equal weight.

  All are long-only, solved with cvxpy's default solver, and the fixed weights are applied to every day's returns.
- **Metrics:** mean daily return × 252, standard deviation × √252, and Sharpe ratio = (mean − 2%) / volatility.

| Portfolio | | Average annual return | Annualised volatility | Sharpe ratio | Cumulative return | Max drawdown |
|---|---|---:|---:|---:|---:|---:|
| MinVar | printed | 0.106511 | 0.128834 | 0.671493 | 0.622428 | −0.160797 |
| | reproduced | 0.106511 | 0.128834 | 0.671492 | 0.622427 | −0.160798 |
| Markowitz++ | printed | 0.374679 | 0.282502 | 1.255491 | 4.205182 | −0.264884 |
| | reproduced | 0.374679 | 0.282502 | 1.255491 | 4.205177 | −0.264884 |
| Equal weight | printed | 0.251120 | 0.215900 | 1.070494 | 2.072677 | −0.286910 |
| | reproduced | 0.251120 | 0.215900 | 1.070494 | 2.072676 | −0.286910 |

- **The regime table** (three periods × three portfolios × three metrics, printed to 0.01%) reproduces to within 0.005 percentage points.
- **The Hybrid** reproduces for all three windows to within 7 × 10⁻⁶. For MA120 the Sharpe ratio is 1.174546 printed and 1.174544 reproduced, with 37 switches.
- **The Monte Carlo tables** of cells 9, 11, 12 and 13 reproduce to the printed two decimals, from the notebook's seed (42).
- **The nine GARCH(1,1) fits** reproduce to within 3 × 10⁻⁴, the difference coming from a newer version of the `arch` package.

### 2.2 One fix at a time

Each row adds one fix to the row above. Sharpe ratios, on the data the notebook had (to 11 December 2025):

| | Start | MinVar | Markowitz++ | Equal weight | Hybrid (MA120) |
|---|---|---:|---:|---:|---:|
| As submitted | 4 Jan 2021 | 0.67 | 1.26 | 1.07 | 1.17 |
| + backtest starts in 2020 Q2 | 1 Apr 2020 | 0.93 | 1.43 | 1.35 | 1.28 |
| + Sharpe against the T-bill rate | | 0.87 | 1.40 | 1.32 | 1.25 |
| + quarterly rebalancing | | 0.87 | 1.41 | 1.36 | 1.21 |
| + 10 bp trading costs | | 0.86 | 1.40 | 1.36 | 1.16 |

- **The start date (§2.3)** is the largest fix. It adds the three quarters of 2020 that the notebook skipped.
- **The risk-free rate.** The notebook subtracted a fixed 2% a year. The T-bill averaged 3.2% over the notebook's sample, and 5.0% in 2023–2024.
- **Rebalancing.** Applying fixed weights to each day's returns rebalances the portfolio to its target every day. The notebook neither stated this nor charged for it. Daily rebalancing trades 6.2 times the portfolio's value a year for Markowitz++ and 3.6 times for equal weight. Quarterly buy-and-hold trades 3.1 and 0.7 times. Letting weights drift raises equal weight (winners are no longer sold every day) and lowers the Hybrid.
- **Costs.** 10 bp per dollar traded, counting the first purchase from cash. The Hybrid also pays for each switch between its two portfolios (§5), so costs hurt it most.

### 2.3 What else the audit found

**The backtest**
- **The first three quarters were skipped.** `pct_change().dropna()` over all nine stocks deleted every day before PLTR's first return (1 October 2020): 440 trading days. Each of the three training windows for 2020 then held no data. Each solve raised `Quadratic form matrices must be symmetric/Hermitian`, and the loop printed `Skip:` among 16 warning lines and moved on. No result mentions the missing quarters. Trading began on 4 January 2021, on a training window of 64 days rather than six months. The notebook's "2020–2021: Pandemic Bull Run" regime is in fact 2021 alone.
- **The Hybrid was selected in-sample.** The notebook compared MA60, MA120 and MA200 on the same data it reported, and presented MA120 as its final result. Even so, plain Markowitz++ beat it on that data: a Sharpe ratio of 1.26 against 1.17, and a shallower drawdown (−26.5% against −28.3%). The signal itself was lagged correctly, using the previous day's close.
- **Solver accuracy.** cvxpy's default solver at that time, OSQP, stops at a loose tolerance. Its weights differ from the exact optimum by up to 0.1 percentage point. The rebuilt optimiser uses Clarabel, an interior-point solver, and checks the solution status.

**The Monte Carlo projection**
- **52 days of inputs.** All four models are estimated on the returns since the last quarter end: 30 September – 11 December 2025, 52 trading days. Annualised, those days give the portfolio a drift of 38% a year, with JNJ alone at 75%. Every model simulates that drift.
- **GARCH on 52 days is degenerate.** Of the nine fits:
  - AAPL has α = 0.80. Then 3α² + 2αβ + β² = 1.97 > 1, so its returns have no finite fourth moment.
  - JNJ has α + β = 1.00.
  - PYPL has ω = α = 0, so its variance decays towards zero.
  - COP has β = 0.
  - Four fits (BRK-B, JNJ, KO, PYPL) have α < 0.001, which means no volatility clustering at all.

  Cell 12's standalone GARCH run produced an excess kurtosis of 165, with one path ending at 1,053 from a start of 100.
- **The first GARCH attempt was not GARCH.** In cell 11, every fit raised `TypeError: 'NoneType' object is not subscriptable`, because an analytic forecast carries no simulations. The code fell back to independent normal shocks for all nine stocks, without their correlation. As a result, its standard deviation was 19.1 against 27.9 for GBM, and its 5% quantile 92.3 against 81.7. The insight printed below that table ("GBM vs GARCH VaR difference: ~10–15% (model risk!)") rests on this fallback. After the fix in cell 13, the two 5% quantiles differ by 0.3.
- **The fixed GARCH** draws shocks with the correlation of raw returns instead of standardised residuals. It also starts the recursion from the last in-sample variance instead of the one-step-ahead forecast.
- **The model-risk conclusions were not tested.** The notebook concluded that GBM "underestimates tail risk", that the t distribution is "better for crash scenarios", and that GARCH is "most realistic" and "better captures 2022 bear market volatility clustering". It also said the models' VaRs differ by 10–20%. Yet its final table puts the four 5% quantiles within 1.1 points (80.7–81.7). Its GARCH was fitted on 52 days of 2025, so it could not capture 2022. The notebook also labelled the 5% quantile of portfolio value "5% VaR (max loss)". A VaR is a quantile of the loss, not a maximum. §7 tests the claims with a daily VaR backtest.

## 3. Rebuilt backtest: method

- **Universe per window.** A stock enters a quarter's optimisation only if it has a return on every day of the training window. Nothing is deleted from the table as a whole.
- **Estimation.** μ and Σ are the sample mean and covariance of daily returns over the previous six months (`train_months` in [`backtest.Config`](src/mvport/backtest.py)).
- **Optimisation** ([`src/mvport/optimize.py`](src/mvport/optimize.py)). These are the notebook's problems, solved exactly:

  ```math
  \text{MinVar: } \min_w \; w^\top \Sigma w \qquad \text{Markowitz++: } \max_w \; w^\top \mu - \gamma \, w^\top \Sigma w, \quad \gamma = 2
  ```

  - Both are subject to $\sum_i w_i = 1$ and $w \ge 0$. Markowitz++ also has the cap $w \le 0.3$.
  - Scaling μ and Σ by 252 leaves the solution unchanged, so γ reads the same in daily or annual units.
  - Each problem is compiled once (cvxpy parameters, with Σ passed as its Cholesky factor) and solved with Clarabel.
  - As in the notebook, weights below 0.01% are set to zero.
- **Holding.** Weights are computed from data up to a quarter's last close, and the portfolio trades at that close. The weights then drift with prices until the next rebalance; the notebook rebalanced daily.
- **Costs.** 10 bp per dollar traded, the first purchase included.
- **Statistics** ([`src/mvport/metrics.py`](src/mvport/metrics.py)).
  - Sharpe ratio on daily returns in excess of the T-bill, × √252.
  - 95% intervals from a stationary bootstrap (Politis and Romano, 1994; mean block of 20 days, 5,000 resamples). The bootstrap keeps the volatility clustering that an i.i.d. bootstrap would destroy.
  - Differences between two strategies are bootstrapped on the same resampled days.
  - The probabilistic Sharpe ratio (Bailey and López de Prado, 2012) is reported in `backtest_summary.csv`.
- **Holdout.** 12 December 2025 – 18 December 2026: every trading day after the notebook's last data point. It was run once, keeping the notebook's universe, γ, cap and moving-average window.

## 4. Backtest results

<p align="center"><img src="reports/figures/equity.png" width="92%"></p>

**By period** (total return):

| | MinVar | Markowitz++ | Equal weight | Hybrid (MA120) | SPY |
|---|---:|---:|---:|---:|---:|
| Apr 2020 – Dec 2021: pandemic rebound | +60.7% | +161.7% | +123.3% | +100.1% | +89.1% |
| 2022: rate hikes | +2.7% | −4.8% | −21.4% | −6.7% | −18.2% |
| 2023 – 2024: AI rally | +7.5% | +181.4% | +140.9% | +164.5% | +57.6% |
| 2025 (to 11 Dec) | +24.3% | +28.9% | +32.1% | +9.7% | +18.6% |
| Holdout (12 Dec 2025 – 18 Dec 2026) | +21.5% | −2.7% | +20.0% | −17.6% | +7.0% |

- **Development.** Markowitz++ compounds fastest: $1 grows to $9.04, against $5.59 for equal weight. It does so at 1.3 times the volatility, so the risk-adjusted gap is small (see Results at a glance). Its drawdowns are deep in both 2022 (−26.4%) and April 2025 (−27.1%).
- **MinVar** is the defensive choice. It is the only portfolio to gain in 2022 and has the smallest drawdown, but it missed most of the AI rally (+7.5% over 2023–2024).
- **Turnover.** Over the full sample, Markowitz++ trades 3.2 times its value a year, MinVar 1.8 and equal weight 0.7.

**The holdout, quarter by quarter:**

| | 12–31 Dec 2025 | 2026 Q1 | Q2 | Q3 | Q4 (to 18 Dec) |
|---|---:|---:|---:|---:|---:|
| MinVar | +0.4% | +4.6% | +3.0% | +9.0% | +3.1% |
| Markowitz++ | −0.9% | +2.1% | +8.3% | +4.8% | −15.3% |
| Equal weight | −1.3% | +2.7% | +4.7% | +15.5% | −2.0% |

- **Equal weight had the leaders.** The best stocks of the holdout were KO (+38.5%) and COP (+38.1%). NVDA (−21.6%) and PYPL (−9.2%) were the only losers. Equal weight held all of them.
- **Markowitz++ held the previous half-year's leaders.**
  - It held AAPL, JNJ, PLTR and TSM in Q1, then COP, JNJ, KO and TSM in Q2–Q3.
  - In Q4 it held AAPL, NVDA, PLTR and TSM, with 27% in NVDA. NVDA cost it 10.3 points that quarter and TSM 6.2.
  - From 6 October to 20 November 2026 it fell 25.8%.

<p align="center"><img src="reports/figures/allocation.png" width="88%"></p>

## 5. The trend overlay

The notebook's Hybrid holds Markowitz++ while the equal-weight portfolio closed above its n-day moving average the day before, and MinVar otherwise. As in the notebook, it holds MinVar until the average has n days of history. The rebuilt version ([`src/mvport/overlay.py`](src/mvport/overlay.py)) charges 10 bp for every switch on the dollars that change hands.

**Every window from 20 to 250 days**, in steps of 10, was tested:

<p align="center"><img src="reports/figures/trend_overlay.png" width="92%"></p>

- **None of the 24 windows beats Markowitz++** in any of three tests:
  - **Development sample:** the best is MA250, at 1.33 against 1.40.
  - **Second half of the sample (2023–2025),** where no warm-up period interferes: the best is MA190, at 1.38 against 1.46.
  - **Holdout:** windows of 210 days and longer never leave Markowitz++, so at best they equal it.
- **Choosing the window honestly does not help.** The window with the best Sharpe ratio in the first half (April 2020 – December 2022) is MA250. On the second half it scores 1.37, against 1.46 for Markowitz++.
- **The notebook's MA120:**
  - It switches 44 times, 6.6 times a year. The switches alone turn over 9 times the portfolio's value a year, which costs 0.9% a year at 10 bp.
  - It holds Markowitz++ on 79% of days.
  - Its Sharpe ratio is 1.16 in development and −0.96 in the holdout.
- **Why it fails.** A trend signal steps out after a drop, often just before a rebound. On the 9 holdout days it was out, Markowitz++ gained 24.9% and MinVar 6.9%. The switches came in pairs: out on 31 March, back on 1 April; out on 26 June, back on 29 June; out on 23 November, back on 24 November. 23 November was Markowitz++'s best day of the year (+12.1%). The overlay stepped out again on 11 December and stayed out to the end of the sample.

## 6. Robustness

**Trading costs** (development Sharpe ratio):

| Cost per dollar traded | 0 bp | 10 bp | 25 bp | 50 bp |
|---|---:|---:|---:|---:|
| MinVar | 0.87 | 0.86 | 0.84 | 0.80 |
| Markowitz++ | 1.41 | 1.40 | 1.38 | 1.35 |
| Equal weight | 1.36 | 1.36 | 1.35 | 1.34 |
| Hybrid (MA120) | 1.21 | 1.16 | 1.09 | 0.98 |

Quarterly portfolios barely notice costs; the Hybrid, with its switching, loses 0.23 between 0 and 50 bp.

**Without the two biggest winners.** Over the development sample NVDA grew 28-fold and PLTR 20-fold (from its listing). The next best, TSM, grew 7-fold.

| | Development Sharpe | Development CAGR | Holdout Sharpe | Holdout CAGR |
|---|---:|---:|---:|---:|
| MinVar | 0.82 | 14.4% | 1.65 | 24.3% |
| Markowitz++ | 1.02 | 23.1% | 0.97 | 20.2% |
| Equal weight | 1.06 | 22.3% | 1.53 | 24.4% |

With all nine stocks, Markowitz++ scores 1.40 and equal weight 1.36 in development. Without NVDA and PLTR, Markowitz++ falls behind equal weight in both periods.

**Risk aversion and the position cap.** 24 combinations of γ and the cap were tested:

<p align="center"><img src="reports/figures/gamma_cap.png" width="88%"></p>

- **The notebook's choice, γ = 2 with a 30% cap,** ranks 10th of 24 in development. The development range is 1.08–1.62, and 14 of the 24 combinations beat equal weight (1.36).
- **In the holdout, none of the 24 beats equal weight (1.00).** The range is −1.02 to 0.84. The best development combination, γ = 0.5 with no cap (1.62), is the worst in the holdout (−1.02).
- **Higher risk aversion holds up better.** It pulls the weights towards minimum variance, and only γ ≥ 10 is positive in the holdout for every cap.

## 7. Risk models

### 7.1 One-day VaR, backtested daily

**Setup** ([`src/mvport/risk.py`](src/mvport/risk.py)):
- **Portfolios:** the three quarterly portfolios.
- **Forecasts:** one day ahead, on each of 1,689 days (1 April 2020 – 18 December 2026), using that morning's holdings and only earlier data.
- **Models:** the notebook's four, made comparable.
  - **Normal:** the notebook's GBM, using the portfolio's mean and standard deviation over the last 252 days.
  - **Student-t:** the same moments, with a unit-variance t(5) quantile.
  - **Historical:** the empirical quantile of the last 252 days. This is the notebook's bootstrap.
  - **GARCH:** GARCH(1,1) per stock with constant conditional correlation (CCC, Bollerslev, 1990) from standardised residuals. It is re-estimated every quarter on up to 504 days and filtered forward daily. A stock with fewer than 250 days of history uses RiskMetrics EWMA (λ = 0.94).
  - **GARCH-t:** the GARCH variance with the t(5) quantile, combining both of the notebook's refinements.
- **Tests:** Kupiec (1995) for the number of exceptions, Christoffersen (1998) for their independence, and the Basel traffic light at 99%.

| Model | 99% VaR exceptions<br>MinVar / Markowitz++ / Equal wt. | 99% passes | 95% VaR exceptions<br>MinVar / Markowitz++ / Equal wt. | 95% passes | Basel red-zone days |
|---|---|---|---|---|---:|
| Normal | 27 / 29 / 28 | 0 of 3 | 76 / 93 / 80 | 1 of 3 | 10.3% |
| Student-t | 22 / 20 / 19 | 3 of 3 | 95 / 107 / 87 | 0 of 3 | 0.5% |
| Historical | 23 / 27 / 25 | 2 of 3 | 96 / 101 / 84 | 2 of 3 | 3.1% |
| GARCH | 20 / 24 / 27 | 2 of 3 | 79 / 91 / 78 | 3 of 3 | 3.4% |
| **GARCH-t** | 14 / 16 / 18 | **3 of 3** | 93 / 100 / 96 | **3 of 3** | **0.0%** |

- Expected exceptions: 16.9 at 99%, 84.5 at 95%.
- A model *passes* if both the Kupiec and the Christoffersen conditional-coverage tests hold at 5%.
- *Basel red-zone days:* the share of days with 10 or more 99% exceptions in the trailing 250 days, averaged over the three portfolios.

Source: [`var_backtest.csv`](reports/results/var_backtest.csv), which also holds the p-values and average VaR.

<p align="center"><img src="reports/figures/var_calibration.png" width="92%"></p>

- **The notebook's GBM (Normal) has too many 99% exceptions for every portfolio,** 27–29 against 16.9 expected. Markowitz++ spends 14% of days in the Basel red zone. This part of the notebook's claim holds.
- **Fat tails alone fix the 99% level but not the 95% level.** With constant volatility, the t model fails at 95% for all three portfolios. Markowitz++ has too many exceptions (107). For MinVar and equal weight the exceptions cluster: the independence test gives p = 0.02 and p < 0.001.
- **Volatility clustering alone fixes the 95% level.** Normal GARCH passes at 95% for all three portfolios, but equal weight has 27 exceptions at 99%.
- **Both together pass everywhere.** GARCH-t passes all six tests, and no portfolio ever enters the red zone. It also passes all six on the 256 holdout days alone. There, the constant-volatility models fail at 95% for MinVar and equal weight, mostly because their exceptions cluster.
- **The GARCH fits are well behaved on two years of data.** Of 238 quarterly fits, 237 are GARCH. The other, PLTR's first quarter, had under 250 days of history and used EWMA. Median persistence (α + β) is 0.958, and 7 fits exceed 0.999.

<p align="center"><img src="reports/figures/var_timeseries.png" width="92%"></p>

### 7.2 The six-month projection against what happened

On 11 December 2025 the notebook projected its Markowitz++ portfolio (NVDA, PLTR and TSM at 30% each, JNJ at 10%) six months ahead. Six months later (126 trading days, to 15 June 2026), the same fixed weights stood at **110.3** from a start of 100.

The rebuilt projection ([`risk.project`](src/mvport/risk.py)) makes the following changes:
- **Estimation window:** 252 days for GBM, Student-t and the bootstrap, and up to 504 for the GARCH variance.
- **GARCH:** CCC correlation, and paths that start from the one-step-ahead variance.
- **Drift:** all four models share one drift, either the 252-day sample mean or zero. They therefore differ only in the shape of the risk.

| | Notebook<br>(52 days) | Rebuilt,<br>historical drift | Rebuilt,<br>zero drift |
|---|---:|---:|---:|
| Expected value | 120.9 – 121.2 | 139.7 – 140.5 | 100.1 – 100.7 |
| 5% quantile | 80.7 – 81.7 | 84.0 – 86.3 | 60.2 – 61.8 |
| Spread of the 5% quantile across the four models | 1.1 | 2.3 | 1.6 |
| Probability of a loss | 22.4 – 23.6% | 13.5 – 15.0% | 54.2 – 55.6% |
| Percentile of the realised value (110.3) | 38 – 39% | 22 – 25% | 68 – 69% |

<p align="center"><img src="reports/figures/mc_projection.png" width="92%"></p>

- **The drift decides the answer.** At its stocks' 252-day mean returns, the portfolio drifts 67% a year (PLTR alone 118%). With that drift, the projection expects 140. With zero drift it expects 100. That choice moves the 5% quantile by 24 points, more than ten times as much as the choice of model (1.1–2.3 points).
- **One outcome cannot validate a distribution.** The realised value lies between the 22nd and 69th percentile under every version, so this test cannot reject any of them. The daily backtest in §7.1, with 1,689 outcomes, can.

## 8. From the course notebook to this repository

| | Course notebook | This repository |
|---|---|---|
| Sample | 4 Jan 2021 – 11 Dec 2025: a global `dropna` removed 2020 | 1 Apr 2020 – 11 Dec 2025, plus a 2026 holdout run once |
| Universe | all nine stocks required on every day | per window: stocks with a full training window |
| Holding | fixed weights every day (implicit daily rebalancing) | quarterly buy-and-hold, weights drift |
| Costs | none | 10 bp per dollar traded, including Hybrid switches |
| Risk-free rate | 2% fixed | 3-month T-bill, daily |
| Optimiser | cvxpy default (OSQP), status unchecked | Clarabel on a parametrised problem, status checked |
| Inference | point estimates | bootstrap intervals, paired differences, probabilistic Sharpe ratio |
| Trend overlay | three windows, best one picked in-sample | 24 windows, chronological selection, switching costs, holdout |
| Robustness | none | costs, universe without NVDA and PLTR, γ × cap grid |
| Monte Carlo | 52 days of inputs, degenerate GARCH fits | 252/504 days, GARCH-CCC from the one-step-ahead variance, common drift, compared with the realised value |
| VaR validation | none | daily VaR on 1,689 days with Kupiec, Christoffersen and Basel tests |
| Code | one notebook | Python package, unit tests, CI, one command per section |

## 9. Limitations and next steps

- **Universe hindsight.** The nine stocks were picked in late 2025, after NVDA and PLTR had risen 28-fold and 20-fold since 2020. No backtest fix removes that bias. Without those two stocks the development edge disappears (§6). A fair test needs a universe fixed in advance, for example the index constituents at each rebalance date.
- **One holdout year.** At 256 days, the holdout's Sharpe intervals are 3–4 wide. It shows that the development edge did not carry over, not that Markowitz++ is worse than equal weight.
- **Estimation error is untreated.** Six-month sample means are noisy, and mean–variance optimisation amplifies their errors (DeMiguel, Garlappi and Uppal, 2009). The natural next steps are shrinkage of the covariance (Ledoit and Wolf, 2004), shrunk or factor-model means, and robust optimisation.
- **Simple costs.** A flat 10 bp per dollar traded, with no market impact, taxes or borrowing. The portfolios are long-only.
- **VaR scope.** The VaR backtest uses returns before costs, at the morning's holdings. It tests one-day VaR only. Expected Shortfall backtests and a DCC correlation model are natural extensions.

## 10. Repository layout and reproduction

```
├── Makefile                    make all: data → notebook → backtest → risk
├── src/mvport/
│   ├── data.py                 Yahoo Finance download and cache, T-bill rate
│   ├── legacy.py               the course notebook, ported cell by cell (reproduction only)
│   ├── optimize.py             long-only minimum-variance and mean-variance (cvxpy + Clarabel)
│   ├── backtest.py             walk-forward engine: universe per window, drifting weights, costs
│   ├── overlay.py              trend overlay (Hybrid) with switching costs
│   ├── metrics.py              Sharpe ratio, drawdown, stationary bootstrap, PSR and DSR
│   ├── risk.py                 rolling VaR (Normal, t, historical, GARCH-CCC), coverage tests, projection
│   └── plots.py                figures
├── scripts/
│   ├── reproduce_notebook.py   §2: reproduce the notebook, then fix it one step at a time
│   ├── run_backtest.py         §4–6: rebuilt backtest, holdout, trend overlay, robustness
│   └── run_risk.py             §7: VaR backtests and the six-month projection
├── tests/                      unit tests on synthetic data (no download needed)
└── reports/
    ├── results/                every number in this README (csv and json)
    └── figures/
```

Requires Python ≥ 3.11.

```bash
make setup      # virtual environment in .venv, installs the package with its test tools
make all        # downloads the data, then runs the three scripts (about 3 minutes)
make test       # unit tests
make lint       # ruff
```

The scripts can also be run one at a time: `make notebook`, `make backtest`, `make risk`. Downloaded prices are cached in `data/raw/`; pass `--refresh` to a script to download them again. Yahoo revises adjusted prices from time to time, so a fresh download can move the last digits.

## Background

Course: *Mathematical Finance*, fall 2025, National Tsing Hua University. The original notebook is not included. [`src/mvport/legacy.py`](src/mvport/legacy.py) reproduces it, and [`scripts/reproduce_notebook.py`](scripts/reproduce_notebook.py) lists every number it printed.

Related: [semiconductor-volatility-forecasting](https://github.com/lyun59/semiconductor-volatility-forecasting) backtests single-stock VaR models, and [spx-sabr-volatility-arbitrage](https://github.com/lyun59/spx-sabr-volatility-arbitrage) audits another course project the same way.

## References

- Bailey, D. H. and López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.
- Bailey, D. H. and López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.
- Basel Committee on Banking Supervision (1996). *Supervisory framework for the use of "backtesting" in conjunction with the internal models approach to market risk capital requirements.*
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bollerslev, T. (1990). Modelling the coherence in short-run nominal exchange rates: a multivariate generalized ARCH model. *Review of Economics and Statistics*, 72(3), 498–505.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy? *Review of Financial Studies*, 22(5), 1915–1953.
- Faber, M. T. (2007). A quantitative approach to tactical asset allocation. *Journal of Wealth Management*, 9(4), 69–79.
- J.P. Morgan / Reuters (1996). *RiskMetrics — Technical Document*, 4th edition.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
- Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7(1), 77–91.
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.

## License

Code is licensed under the [MIT License](LICENSE). Market data are not redistributed.
