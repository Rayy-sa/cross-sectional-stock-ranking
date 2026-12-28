# Large-Scale Equity Ranking & Performance Analysis: Auditing Bias and Cost Impact on 7.7M Market Records (2010–2026)

A large-scale tabular machine learning and quantitative analysis project built on **7.71 million daily records across 2,849 Shenzhen A-Share equities (2010–2026)**. Instead of predicting raw closing prices of a single ticker, this project builds a **cross-sectional ranking pipeline** using LightGBM, audits lookahead and execution bias, validates decile monotonicity, and evaluates realistic portfolio rebalancing strategies net of transaction costs against the **CSI 300** benchmark.

---

## Key Highlights (Out-of-Sample: 2024–2026)

- **67% RAM Reduction:** Optimized raw ingestion from **10.74 GB to 3.54 GB** via `float32`/`category` downcasting and Parquet caching while keeping `float64` precision for return calculations.
- **Execution Bias Audit:** Eliminated close-to-close overnight-gap illusion (`IC 0.1032`) by aligning training and evaluation to realistic **Adjusted Open-to-Open** returns (`open * adj_factor`), achieving a **Mean Daily Rank IC of 0.0664** (**ICIR: 0.5806**, **74.51%** positive-IC days).
- **Strong Decile Monotonicity:** Annualized returns scale cleanly from **-48.33% (D0)** to **+50.59% (D9)**—a ~99 percentage point spread without extreme tail decay.
- **Net Outperformance vs. Benchmark:** **Top-50 Weekly Rebalancing (Net)** achieved **+82.21% Total Return** (**31.32% annualized**), nearly doubling the **CSI 300 (+42.50%)** after a `0.15%` per-rebalance transaction cost.

---

## Methodology & Audit Findings

### 1. Memory Optimization & Data Hygiene
- **Dataset:** `pusw/stock-data` (Hugging Face) — 7,710,244 rows, 2,849 tickers, 118 features (OHLCV, technical indicators, money flow, market indices, and L1–L3 sector classifications).
- Downcast continuous features to `float32` and high-cardinality repeated strings (`ts_code`, sector codes) to `category`.
- Replaced `inf`/`-inf` ratio artifacts with `NaN`, filtered illiquid/zero-volume days and extreme data anomalies, and cached the cleaned dataset in Parquet format.

### 2. Strict Temporal Split & Execution Bias Audit
To prevent data leakage, the dataset was split chronologically without shuffling:
- **Train:** 2010–2021
- **Validation:** 2022–2023
- **Test (Out-of-Sample):** 2024–2026

The baseline model trained on raw `next_pct_chg` (close-to-close) produced a suspiciously high **Mean Daily Rank IC of 0.1032 (ICIR: 0.8862)**. Auditing single-feature correlations ruled out feature leakage; the root cause was **execution bias**—daily signals computed after market close on day $t$ cannot be executed at day $t$'s close. Re-aligning the target to **Adjusted Open-to-Open** (entering at $t+1$ open, exiting at $t+2$ open) yielded a realistic **Mean Daily Rank IC of 0.0664 (ICIR: 0.5806)**.

### 3. Decile Monotonicity Check
Sorting all test-set equities daily into 10 deciles (**D0 = lowest predicted score** to **D9 = highest predicted score**) confirms strong cross-sectional separation, rising from **-48.33% (D0)** to **+50.59% (D9)**.

![Decile Monotonicity Check](assets/decile_monotonicity.png)

---

## Out-of-Sample Backtesting Results (2024–2026)

Comparing **Top-50 Long-Only** daily vs. weekly rebalancing (every 5 trading days) with an estimated **0.15% transaction cost + slippage per rebalance** against the CSI 300 benchmark:

![Equity Curve Backtest](assets/equity_curve_backtest.png)

| Strategy (Adjusted Open-to-Open) | Total Return (%) | Annualized Return (%) | Sharpe Ratio | Max Drawdown (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Top-50 Daily (Gross)** | 218.43% | 68.88% | 2.11 | -35.15% |
| **Top-50 Daily (Net -0.15%/day)** | 38.22% | 15.77% | 0.48 | -37.39% |
| **Top-50 Weekly (Gross)** | 115.06% | 41.58% | 1.00 | -35.25% |
| **Top-50 Weekly (Net -0.15%/week)** | **82.21%** | **31.32%** | **0.75** | **-35.59%** |
| **CSI 300 Benchmark** | 42.50% | 17.45% | 0.82 | -19.15% |

### Key Takeaways
- **Turnover Decay:** Daily rebalancing looks exceptional gross (+218.43%), but daily transaction fees erode net returns to **+38.22%**—underperforming the passive CSI 300 (+42.50%).
- **Weekly Rebalancing Preserves Alpha:** Reducing turnover to weekly preserves **+82.21% net total return** (+31.32% annualized), significantly outperforming the benchmark.
- **Risk-Return Trade-Off:** Because the universe includes small- and mid-cap stocks, the Top-50 portfolio experienced a deeper drawdown (**-35.59%** vs. **-19.15%** during the early-2024 small-cap selloff), resulting in a slightly lower Sharpe ratio (0.75 vs. 0.82) despite much higher absolute returns.

---

## Repository Structure

```text
├── assets/
│   ├── decile_monotonicity.png       # Annualized return across prediction deciles (D0–D9)
│   └── equity_curve_backtest.png     # Cumulative growth: Top-50 Daily/Weekly vs. CSI 300
├── notebooks/
│   └── equity_ranking_pipeline.ipynb # End-to-end 6-stage Colab notebook
├── .gitignore
├── requirements.txt
└── README.md
