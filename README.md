# Financial Analysis & Quantitative Trading Scripts

A comprehensive suite of quantitative finance and investment tools designed for portfolio optimization, strategy backtesting, option pricing, risk simulation, factor regression, and machine learning-driven anomaly detection. 

These scripts download real-time and historical financial data from **Yahoo Finance** and the **Ken French Data Library** to provide actionable investment insights, risk metrics, and interactive visualizations.

---

## 📋 Table of Contents
1. [Prerequisites & Installation](#-prerequisites--installation)
2. [Scripts Overview](#-scripts-overview)
3. [Deep Dive into Scripts](#-deep-dive-into-scripts)
    - [1. Strategy Backtester (`backtester.py`)](#1-strategy-backtester-backtesterpy)
    - [2. Portfolio Analyzer (`portfolio_analyzer.py`)](#2-portfolio-analyzer-portfolio_analyzerpy)
    - [3. Risk Parity Portfolio Builder (`risk_parity.py`)](#3-risk-parity-portfolio-builder-risk_paritypy)
    - [4. Portfolio Risk Simulator (`risk_simulator.py`)](#4-portfolio-risk-simulator-risk_simulatorpy)
    - [5. Fama-French Factor Analysis (`factor_analysis.py`)](#5-fama-french-factor-analysis-factor_analysispy)
    - [6. Black-Scholes Options Pricer (`options_pricer.py`)](#6-black-scholes-options-pricer-options_pricerpy)
    - [7. Machine Learning Signals (`ml_signals.py`)](#7-machine-learning-signals-ml_signalspy)
    - [8. Stock Growth Screener (`stock_screener.py`)](#8-stock-growth-screener-stock_screenerpy)
4. [General Workflow & Data Sourcing](#-general-workflow--data-sourcing)
5. [Disclaimer](#-disclaimer)

---

## ⚙️ Prerequisites & Installation

To run these scripts, you need **Python 3.8+** installed. You can install all required dependencies using `pip`:

```bash
pip install numpy pandas yfinance matplotlib scipy statsmodels pandas-datareader scikit-learn plotly
```

### Dependency Breakdown:
* **Data Retrieval**: `yfinance` (historical market data), `pandas-datareader` (Fama-French academic factors).
* **Data Processing**: `numpy`, `pandas`.
* **Statistics & Machine Learning**: `scipy` (optimization & probability distributions), `statsmodels` (ordinary least squares regression), `scikit-learn` (Isolation Forest anomaly detection).
* **Plotting & Visuals**: `matplotlib` (static charts), `plotly` (interactive HTML charts).

---

## 🔍 Scripts Overview

| Script Name | Financial Purpose | Core Methodology | Primary Outputs |
| :--- | :--- | :--- | :--- |
| **`backtester.py`** | Backtest technical trading strategies. | SMA, RSI, Momentum; shifts signals to avoid look-ahead bias. | Backtest statistics table & `backtest_results.png` |
| **`portfolio_analyzer.py`** | Optimize stock allocations. | Markowitz Mean-Variance optimization (SLSQP), correlation matrices. | Rebalancing instructions & `efficient_frontier.png` |
| **`risk_parity.py`** | Allocate weights based only on risk. | Equal Risk Contribution (ERC) numerical solver, Inverse Volatility. | Weights/risk charts & `risk_parity_comparison.png` |
| **`risk_simulator.py`** | Assess tail-risk and stress-test portfolios. | Monte Carlo simulation (10,000 paths), VaR, CVaR, historical crisis replay. | Fan chart (`monte_carlo_fan.png`), `drawdown.png` |
| **`factor_analysis.py`** | Decompose stock returns into risk factors. | Fama-French 3-Factor & 5-Factor + Momentum OLS regressions. | Factor loading interpretation & `factor_rolling.png` |
| **`options_pricer.py`** | Calculate option Greeks and Implied Volatility. | Black-Scholes-Merton model, Brent's root-finding numerical solver. | Volatility smile and Greeks plots `options_analysis.png` |
| **`ml_signals.py`** | Identify unusual trading volume & volatility. | Scikit-learn's Isolation Forest anomaly detection model. | Interactive chart `{ticker}_ml_signals.html` |
| **`stock_screener.py`** | Identify fast-growing stocks. | Multi-factor ranking (Rev/Earn Growth, ROE, Momentum). | Ranked growth prospect table. |

---

## 💡 Deep Dive into Scripts

### 1. Strategy Backtester (`backtester.py`)

* **Why?** 
  Before risking real capital on a trading rule, you need to understand how it performed historically. A common trap is "look-ahead bias" (incorporating future information into past trades) or ignoring transaction fees. This script provides a realistic sandbox to evaluate simple strategies under transaction costs.
* **How?** 
  It implements three core strategies:
  1. **SMA Crossover**: Trend-following strategy (Fast SMA > Slow SMA).
  2. **RSI Mean Reversion**: Buy when oversold (RSI < threshold), exit when overbought (RSI > threshold).
  3. **Momentum**: Long if the price return over the past $N$ days is positive.
  
  To prevent look-ahead bias, it enforces **$t+1$ execution**: the signal calculated at the close of day $t$ is executed at the close of day $t+1$. It subtracts custom transaction commissions from returns on every position transition.
* **How to run:**
  ```bash
  python3 backtester.py
  ```
* **Inputs & Outputs:**
  * **Interactive Inputs**: Ticker symbol (e.g., `AAPL`), history period (e.g., `10y`), strategy choice, custom strategy parameters, and commission rate (e.g., `0.05%`).
  * **Console Outputs**: Comprehensive performance metrics (CAGR, Annualized Volatility, Sharpe Ratio, Max Drawdown, number of trades, and time in market) comparing the strategy to a passive Buy & Hold.
  * **Saved File**: `backtest_results.png` (price chart with entry/exit points, log-scale equity curves, and drawdown curves).

---

### 2. Portfolio Analyzer (`portfolio_analyzer.py`)

* **Why?** 
  Markowitz's Modern Portfolio Theory (MPT) teaches that diversification reduces idiosyncratic risk. However, naive MPT optimization can result in "error maximization," heavily concentrating capital in 1 or 2 historically high-performing assets. This script applies constraints to ensure practical, realistic diversification.
* **How?** 
  It computes a correlation matrix and calculates each asset's beta relative to the S&P 500. It then solves the Markowitz optimization problem using Scipy's SLSQP optimizer:
  1. **Maximum Sharpe Ratio Portfolio**: Maximizes return per unit of risk.
  2. **Minimum Volatility Portfolio**: Minimizes overall portfolio variance.
  
  To avoid concentration, it imposes customizable weight bounds (default: min 5%, max 30% per ticker). If you provide the shares you currently own, the script generates explicit **buy/sell rebalancing orders** in dollar and share amounts to transition your current portfolio to the chosen optimal portfolio.
* **How to run:**
  ```bash
  python3 portfolio_analyzer.py
  ```
* **Inputs & Outputs:**
  * **Interactive Inputs**: Comma-separated tickers (e.g., `AAPL,MSFT,GOOGL,AMZN,NVDA`), lookback period, and optional current share quantities.
  * **Console Outputs**: Correlation matrix, individual stock beta values, optimal weight allocations, expected returns, volatility, Sharpe ratios, and rebalancing recommendations.
  * **Saved Files**: `correlation_matrix.png` (colored heatmap) and `efficient_frontier.png` (a scatter plot of 10,000 random portfolios with the Max Sharpe and Min Volatility portfolios highlighted).

---

### 3. Risk Parity Portfolio Builder (`risk_parity.py`)

* **Why?** 
  Standard portfolio optimization relies on historical expected returns, which are notoriously difficult to estimate and highly unstable. Risk Parity discards expected returns entirely, focusing solely on the asset covariance matrix. This methodology (famously used in Ray Dalio's Bridgewater "All Weather" fund) balances assets based on their risk contribution rather than capital weight.
* **How?** 
  It constructs four portfolios:
  1. **Equal Weights (1/N)**: Naive benchmark.
  2. **Inverse Volatility**: Naive risk parity where weights are proportional to $1/\sigma_i$ (ignores asset correlations).
  3. **True Risk Parity (Equal Risk Contribution)**: Solves an optimization problem to find weights where the *Marginal Risk Contribution* of each asset is identical:
     $$\text{Total Risk Contribution}_i = w_i \times \frac{(\Sigma w)_i}{\sigma_p} = \frac{\sigma_p}{N}$$
  4. **Minimum Variance**: Minimizes portfolio volatility without return inputs.
* **How to run:**
  ```bash
  python3 risk_parity.py
  ```
* **Inputs & Outputs:**
  * **Interactive Inputs**: Ticker list (e.g., `SPY,QQQ,TLT,GLD`), lookback period.
  * **Console Outputs**: Asset weights, percentage risk contributions, and backtest results showing the historical performance of all four portfolios.
  * **Saved File**: `risk_parity_comparison.png` (a three-panel plot showing portfolio weights, asset risk contributions, and backtested historical equity curves).

---

### 4. Portfolio Risk Simulator (`risk_simulator.py`)

* **Why?** 
  Understanding a portfolio's downside risk is critical for survival. Typical metrics like standard deviation assume normal distributions, which severely underestimate the frequency of extreme events ("fat tails"). This script simulates future returns and replays historical financial crises to assess tail-risk.
* **How?** 
  1. **Monte Carlo Simulation**: Simulates 10,000 geometric Brownian motion price paths for the portfolio one year forward (252 trading days) based on the historical mean and volatility of portfolio log returns.
  2. **Value at Risk (VaR) & Conditional VaR (CVaR)**: Computes the 95% and 99% historical VaR (maximum expected loss over a specific horizon at a given confidence level) and CVaR (the average loss on days when the VaR threshold is breached).
  3. **Historical Stress Testing**: Replays the performance of your exact portfolio allocations through actual historical crises: the 2000 Dot-com crash, the 2008 Global Financial Crisis, and the 2020 COVID-19 crash.
  4. **Maximum Drawdown**: Measures the worst peak-to-trough drop in historical data, tracking how long it took to hit bottom and how long it took to recover.
* **How to run:**
  ```bash
  python3 risk_simulator.py
  ```
* **Inputs & Outputs:**
  * **Interactive Inputs**: Ticker list, portfolio size in USD, and custom allocation weights.
  * **Console Outputs**: Monte Carlo statistical distribution (worst 5%, median, best 5%), probability of ending the year with a loss, VaR/CVaR statistics, and step-by-step stress test losses.
  * **Saved Files**: `monte_carlo_fan.png` (showing a fan chart of paths) and `drawdown.png` (highlighting peak-to-trough drawdown cycles over time).

---

### 5. Fama-French Factor Analysis (`factor_analysis.py`)

* **Why?** 
  A stock's return is driven by more than just broad market movements. Fama and French developed regression frameworks to explain asset returns using systematic risk factors. Analyzing these exposures (factor loadings) reveals whether a portfolio manager is generating true excess return ("alpha") or simply taking on leveraged risk ("beta").
* **How?** 
  It downloads daily factor data from Dartmouth Professor Ken French's database and runs two Ordinary Least Squares (OLS) regressions:
  * **Fama-French 3-Factor Model**: Decomposes excess returns into:
    * **Mkt-RF**: Broad market equity risk premium.
    * **SMB (Small Minus Big)**: Size premium (small-cap vs. large-cap).
    * **HML (High Minus Low)**: Value premium (high book-to-market vs. low book-to-market).
  * **Fama-French 5-Factor + Momentum Model**: Adds **RMW** (profitability: Robust Minus Weak), **CMA** (investment: Conservative Minus Aggressive capex), and Carhart's **MOM** (momentum).
  
  The script translates the regression coefficients into plain-English descriptions of the asset's investment profile.
* **How to run:**
  ```bash
  python3 factor_analysis.py
  ```
* **Inputs & Outputs:**
  * **Interactive Inputs**: Ticker symbol (US equities work best, e.g., `NVDA`) and years of history (1 to 30).
  * **Console Outputs**: Detailed regression coefficient tables, t-statistics, p-values (statistical significance), Adjusted $R^2$, annualized Alpha, and a written narrative explaining the stock's size, value, profitability, investment, and momentum tilts.
  * **Saved File**: `factor_rolling.png` (rolling OLS coefficients over a 126-day moving window to show how factor tilts shift over time).

---

### 6. Black-Scholes Options Pricer (`options_pricer.py`)

* **Why?** 
  Options prices reflect market expectations. Knowing the theoretical "fair value" of an option and comparing it to actual market prices reveals whether options are under- or overvalued. Plotting implied volatilities across strikes also illustrates the market's perception of tail risk (skew).
* **How?** 
  * **Black-Scholes-Merton Pricing**: Calculates theoretical values for European calls and puts using spot price, strike price, days to maturity, risk-free interest rate, and historical stock volatility.
  * **Numerical Implied Volatility (IV)**: Solves for the volatility ($\sigma$) that equates the Black-Scholes formula to the actual market mid-price (bid-ask average) using Brent's root-finding method (`brentq` from scipy).
  * **Option Greeks**: Computes the partial derivatives of the option value:
    * **Delta ($\Delta$)**: Sensitivity to stock price.
    * **Gamma ($\Gamma$)**: Acceleration of delta.
    * **Theta ($\Theta$)**: Time decay per calendar day.
    * **Vega**: Sensitivity to volatility.
    * **Rho ($\rho$)**: Sensitivity to interest rates.
  * **Insights**: Computes the **Volatility Risk Premium (VRP)** (IV vs. Historical Volatility) and **Put Skew** (IV differences between calls and puts of the same DTE).
* **How to run:**
  ```bash
  python3 options_pricer.py
  ```
* **Inputs & Outputs:**
  * **Interactive Inputs**: Option-eligible stock ticker (e.g., `AAPL`) and selection of expiration date from the active list.
  * **Console Outputs**: Organized table comparing strike prices, bid/ask mid-prices, theoretical BS values, calculated IV, and all 5 Greeks. Provides key insights on VRP and Put Skew.
  * **Saved File**: `options_analysis.png` (three charts showing the implied volatility smile, the market vs. theoretical price regression, and Delta & Gamma curves vs. strike).

---

### 7. Machine Learning Signals (`ml_signals.py`)

* **Why?** 
  Financial markets are subject to sudden shifts in regime, driven by corporate events, earnings, or macroeconomic shocks. Finding these turning points manually across historical data is tedious. This script uses machine learning to automatically flag statistically unusual trading sessions.
* **How?** 
  It constructs a multidimensional feature matrix for each trading day containing:
  1. Daily log return
  2. Absolute return
  3. High-Low range (normalized by Close price)
  4. Open-to-Close return
  5. Volume ratio (daily volume divided by 20-day moving average volume)
  
  It fits an **Isolation Forest** (an unsupervised tree-based ensemble algorithm) to partition the data. Days that isolate quickly (requiring fewer splits) are designated as outliers. It isolates a user-defined percentage of anomalies (default is top 2% of days).
* **How to run:**
  ```bash
  python3 ml_signals.py
  ```
* **Inputs & Outputs:**
  * **Interactive Inputs**: Ticker symbol, data period (e.g., `5y`), and anomaly contamination rate.
  * **Console Outputs**: Multi-period historical volatility, Isolation Forest training metrics, and a table showing the top 10 most anomalous trading days with their corresponding metrics.
  * **Saved File**: `{ticker}_ml_signals.html` (an interactive Plotly visualization featuring subplots of price with red anomaly markers, colored volume bars, and 21-day rolling volatility).

### 8. Stock Growth Screener (`stock_screener.py`)

* **Why?**
  Identifying companies with strong fundamental growth and market momentum is a key strategy for many investors, especially in competitive environments like the Bloomberg Terminal Competition. This script automates the process of filtering through a list of stocks to find those with the most promising growth profiles.
* **How?**
  It aggregates four key metrics for each ticker:
  1. **Revenue Growth**: Year-over-year growth in top-line sales.
  2. **Earnings Growth**: Year-over-year growth in net income/EPS.
  3. **Return on Equity (ROE)**: Efficiency of the company in generating profits from shareholders' equity.
  4. **6-Month Momentum**: Price performance over the last half-year to ensure the market is recognizing the growth.

  The script calculates a **Growth Score (0-100)** for each stock by ranking it against the others in the provided list across these four metrics. It uses a weighted average (30% Revenue, 30% Earnings, 20% ROE, 20% Momentum) of the percentile ranks.
* **How to run:**
  ```bash
  python3 stock_screener.py
  ```
* **Inputs & Outputs:**
  * **Interactive Inputs**: Ticker symbols (comma-separated) or use the built-in default list of major growth stocks.
  * **Console Outputs**: A ranked table showing the Growth Score, raw growth metrics, price momentum, and forward P/E ratios for valuation context.

---

## 🔄 General Workflow & Data Sourcing

1. **API Limitations**: The scripts rely on `yfinance`, which queries public Yahoo Finance endpoints. If you send too many requests in a short time, you may receive temporary IP rate limits.
2. **Date Alignment**: When building portfolios or running factor regressions, data is inner-joined on dates. If assets have different IPO dates, the script automatically trims the dataset to the shortest common historical denominator.
3. **Fama-French Daily Latency**: Fama-French daily factor files are updated monthly by Dartmouth. The most recent ~15-30 days of market returns may not have official academic factors available yet. The regression automatically trims the asset returns to match the latest available factor date.

---

## ⚠️ Disclaimer

**These scripts are provided for educational and analytical purposes only.** They do not constitute investment advice, financial planning, or a recommendation to buy or sell any security. Quantitative models are based on historical assumptions that may not hold true in future market regimes. Past performance is no guarantee of future results. 
