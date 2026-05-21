"""
Portfolio Analyzer — investment portfolio analysis tool.

Features:
  1. Downloads historical stock prices from Yahoo Finance by ticker symbols.
  2. Builds correlation matrix of returns.
  3. Calculates Beta coefficient for each stock relative to S&P 500.
  4. Optionally analyzes the user's CURRENT portfolio (by share quantities)
     and shows rebalancing suggestions to reach the optimum.
  5. Performs portfolio optimization using Markowitz method with
     diversification constraints (min/max weight per ticker) to avoid
     corner solutions where all weight goes into 1–2 stocks.

Usage:  python3 portfolio_analyzer.py
"""

import sys
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize


# ----------------------------- CONFIG ----------------------------- #

RISK_FREE_RATE = 0.04        # short-term US Treasury yield (~4%)
TRADING_DAYS = 252
BENCHMARK = "^GSPC"          # S&P 500

# Diversification constraints — prevents Markowitz from concentrating
# the portfolio in 1–2 best-historical-return stocks ("error maximization").
# Bounds are auto-relaxed if they make the problem infeasible
# (e.g. with too few or too many tickers).
MIN_WEIGHT = 0.05            # minimum 5% per ticker
MAX_WEIGHT = 0.30            # maximum 30% per ticker


# ----------------------------- USER INPUT ----------------------------- #

def get_user_input():
    print("=" * 60)
    print("  INVESTMENT PORTFOLIO ANALYZER")
    print("=" * 60)
    print("\nEnter stock tickers separated by commas.")
    print("Example: AAPL, MSFT, GOOGL, AMZN, NVDA")
    raw = input("> ").strip()
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]

    if len(tickers) < 2:
        print("Error: minimum 2 tickers required.")
        sys.exit(1)

    print("\nDo you want to enter how many shares you own of each ticker?")
    print("(this lets the script compare YOUR portfolio with the optimum)")
    print("y = yes, Enter = no")
    answer = input("> ").strip().lower()

    quantities = None
    if answer in ("y", "yes"):
        quantities = {}
        print("\nEnter the number of shares for each ticker (0 if none, decimals OK):")
        for t in tickers:
            while True:
                raw_q = input(f"  {t} > ").strip()
                try:
                    q = float(raw_q) if raw_q else 0.0
                    if q < 0:
                        print("    Please enter a non-negative number.")
                        continue
                    quantities[t] = q
                    break
                except ValueError:
                    print("    Not a valid number, try again.")
        if sum(quantities.values()) == 0:
            print("All quantities are zero — current portfolio analysis will be skipped.")
            quantities = None

    print("\nFor which period to analyze? (Enter = 3y)")
    print("Options: 1y, 2y, 3y, 5y, 10y, max")
    period = input("> ").strip() or "3y"

    return tickers, period, quantities


# ----------------------------- DATA DOWNLOAD ----------------------------- #

def download_data(tickers, period):
    print(f"\n[1/4] Downloading quotes for period {period}...")
    symbols = tickers + [BENCHMARK]
    data = yf.download(symbols, period=period, progress=False, auto_adjust=True)

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]].rename(columns={"Close": symbols[0]})

    prices = prices.dropna(axis=1, how="all").dropna()

    if prices.empty:
        print("Error: failed to download data. Check ticker symbols.")
        sys.exit(1)

    missing = [t for t in symbols if t not in prices.columns]
    if missing:
        print(f"  Warning: data not found for {missing}, excluded from analysis.")

    print(f"  Loaded {len(prices)} trading days for {len(prices.columns)} instruments.")
    return prices


def calculate_returns(prices):
    """Simple daily returns: (P_t - P_{t-1}) / P_{t-1}.

    Simple returns are used (not log returns) so that portfolio returns
    aggregate linearly with weights:  R_portfolio = sum(w_i * R_i)  exactly.
    """
    return (prices / prices.shift(1) - 1).dropna()


# ----------------------------- CORRELATION ----------------------------- #

def show_correlation(returns, tickers):
    print("\n[2/4] Correlation matrix of returns:")
    corr = returns[tickers].corr()
    print(corr.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(tickers)))
    ax.set_yticks(range(len(tickers)))
    ax.set_xticklabels(tickers, rotation=45)
    ax.set_yticklabels(tickers)
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", color="black", fontsize=9)
    plt.colorbar(im, label="Correlation")
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig("correlation_matrix.png", dpi=120)
    plt.close()
    print("  Saved: correlation_matrix.png")


# ----------------------------- BETA COEFFICIENT ----------------------------- #

def calculate_betas(returns, tickers):
    print("\n[3/4] Beta coefficients relative to S&P 500:")
    market = returns[BENCHMARK]
    market_var = market.var()

    print(f"{'Ticker':<10}{'Beta':<10}Interpretation")
    print("-" * 60)
    betas = {}
    for t in tickers:
        beta = returns[t].cov(market) / market_var
        betas[t] = beta

        if beta > 1.2:
            note = "aggressive — more volatile than market"
        elif beta > 0.8:
            note = "close to market"
        elif beta > 0:
            note = "defensive — less volatile"
        else:
            note = "moves opposite to market"

        print(f"{t:<10}{beta:<10.3f}{note}")
    return betas


# ----------------------------- CURRENT PORTFOLIO ----------------------------- #

def portfolio_stats(weights, mean_returns, cov_matrix):
    """Annualized portfolio return, volatility, and Sharpe ratio.

    Assumes `mean_returns` and `cov_matrix` are computed from SIMPLE daily
    returns, so that:
        R_portfolio_daily   = sum(w_i * R_i_daily)           (exact)
        Var_portfolio_daily = w' * Cov * w                   (exact)
    Annualization: multiply mean by 252 days, variance by 252 (std by sqrt 252).
    """
    ret = np.sum(mean_returns * weights) * TRADING_DAYS
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * TRADING_DAYS, weights)))
    sharpe = (ret - RISK_FREE_RATE) / vol if vol > 0 else 0
    return ret, vol, sharpe


def analyze_current_portfolio(prices, returns, tickers, quantities):
    """Show current portfolio composition and stats."""
    print("\n[*] YOUR CURRENT PORTFOLIO")
    print("-" * 60)

    latest_prices = prices[tickers].iloc[-1]
    values = {t: quantities.get(t, 0) * latest_prices[t] for t in tickers}
    total_value = sum(values.values())

    if total_value == 0:
        print("  Portfolio value is zero — skipping.")
        return None

    current_weights = {t: values[t] / total_value for t in tickers}

    print(f"{'Ticker':<8}{'Shares':>10}{'Price':>12}{'Value':>14}{'Weight':>10}")
    print("-" * 60)
    for t in tickers:
        if quantities.get(t, 0) > 0:
            price_str = f"${latest_prices[t]:,.2f}"
            value_str = f"${values[t]:,.2f}"
            print(f"{t:<8}{quantities[t]:>10.2f}{price_str:>12}{value_str:>14}"
                  f"{current_weights[t]*100:>9.2f}%")
    print("-" * 60)
    total_str = f"${total_value:,.2f}"
    print(f"{'TOTAL':<8}{'':>10}{'':>12}{total_str:>14}")

    # Stats with current weights — uses simple returns
    w_array = np.array([current_weights[t] for t in tickers])
    mean_r = returns[tickers].mean()
    cov_m = returns[tickers].cov()
    ret, vol, sharpe = portfolio_stats(w_array, mean_r, cov_m)

    print(f"\n  Expected annual return: {ret * 100:.2f}%")
    print(f"  Annual volatility:      {vol * 100:.2f}%")
    print(f"  Sharpe Ratio:           {sharpe:.3f}")

    return current_weights, total_value, latest_prices


def show_rebalancing(current_weights, optimal_weights, total_value, latest_prices, tickers, target_name):
    """Print buy/sell suggestions to move current portfolio to optimal weights."""
    print(f"\n  Rebalancing to {target_name}:")
    print(f"{'Ticker':<8}{'Current':>10}{'Target':>10}  Action")
    print("-" * 60)
    for t, opt_w in zip(tickers, optimal_weights):
        cur_w = current_weights.get(t, 0)
        diff_value = (opt_w - cur_w) * total_value
        diff_shares = diff_value / latest_prices[t]

        if abs(diff_value) < 1:
            action = "hold"
        elif diff_value > 0:
            action = f"BUY  {diff_shares:>6.2f} shares  (~${diff_value:,.0f})"
        else:
            action = f"SELL {abs(diff_shares):>6.2f} shares  (~${abs(diff_value):,.0f})"
        print(f"{t:<8}{cur_w*100:>9.2f}%{opt_w*100:>9.2f}%  {action}")


# ----------------------------- MARKOWITZ OPTIMIZATION ----------------------------- #

def get_weight_bounds(n_tickers, min_w=MIN_WEIGHT, max_w=MAX_WEIGHT):
    """Return feasible (min_w, max_w) for given number of tickers.

    For the optimization to have any solution, we need:
        min_w * n <= 1 <= max_w * n
    i.e. the equal-weight portfolio (1/n on each) must satisfy both bounds.
    If the requested bounds don't satisfy this, they get relaxed toward 1/n.
    """
    equal = 1.0 / n_tickers
    adjusted_min = min(min_w, equal)
    adjusted_max = max(max_w, equal)
    return adjusted_min, adjusted_max


def optimize(returns, tickers, objective):
    n = len(tickers)
    mean_r = returns[tickers].mean()
    cov_m = returns[tickers].cov()

    min_w, max_w = get_weight_bounds(n)

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((min_w, max_w) for _ in range(n))
    x0 = np.array([1 / n] * n)

    if objective == "sharpe":
        target = lambda w: -portfolio_stats(w, mean_r, cov_m)[2]
    elif objective == "min_vol":
        target = lambda w: portfolio_stats(w, mean_r, cov_m)[1]
    else:
        raise ValueError(objective)

    result = minimize(target, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        print(f"  Warning: optimizer did not converge cleanly ({result.message}).")
    return result.x, mean_r, cov_m


def print_portfolio(name, weights, stats, tickers):
    ret, vol, sharpe = stats
    print(f"\n--- {name} ---")
    print(f"  Expected annual return:   {ret * 100:.2f}%")
    print(f"  Annual volatility (risk): {vol * 100:.2f}%")
    print(f"  Sharpe Ratio:             {sharpe:.3f}")
    print("  Weights:")
    for t, w in zip(tickers, weights):
        print(f"    {t:<6} {w * 100:6.2f}%")


def run_markowitz(returns, tickers):
    n = len(tickers)
    min_w, max_w = get_weight_bounds(n)

    print("\n[4/4] Portfolio optimization using Markowitz method...")
    print(f"  Constraints: each weight in [{min_w*100:.1f}%, {max_w*100:.1f}%], sum = 100%")
    if (min_w, max_w) != (MIN_WEIGHT, MAX_WEIGHT):
        print(f"  (auto-adjusted from default [{MIN_WEIGHT*100:.0f}%, "
              f"{MAX_WEIGHT*100:.0f}%] to keep the problem feasible "
              f"with {n} tickers)")

    w_sharpe, mean_r, cov_m = optimize(returns, tickers, "sharpe")
    stats_sharpe = portfolio_stats(w_sharpe, mean_r, cov_m)
    print_portfolio("Portfolio with MAXIMUM Sharpe Ratio", w_sharpe, stats_sharpe, tickers)

    w_minvol, _, _ = optimize(returns, tickers, "min_vol")
    stats_minvol = portfolio_stats(w_minvol, mean_r, cov_m)
    print_portfolio("Portfolio with MINIMUM Volatility", w_minvol, stats_minvol, tickers)

    plot_efficient_frontier(mean_r, cov_m, len(tickers), stats_sharpe, stats_minvol,
                            min_w, max_w)
    return w_sharpe, w_minvol


def plot_efficient_frontier(mean_r, cov_m, n, stats_sharpe, stats_minvol, min_w, max_w):
    """Plot the cloud of random feasible portfolios + the two optima."""
    print(f"\nPlotting efficient frontier (10,000 random portfolios within constraints)...")
    n_random = 10000
    results = np.zeros((3, n_random))
    rng = np.random.default_rng(42)

    # Generate random feasible weights using a constrained Dirichlet sampler:
    # rejection sampling keeps it simple and correct for moderate n.
    accepted = 0
    attempts = 0
    while accepted < n_random and attempts < n_random * 50:
        attempts += 1
        w = rng.random(n)
        w /= w.sum()
        if (w >= min_w - 1e-9).all() and (w <= max_w + 1e-9).all():
            ret, vol, sharpe = portfolio_stats(w, mean_r, cov_m)
            results[0, accepted] = vol
            results[1, accepted] = ret
            results[2, accepted] = sharpe
            accepted += 1

    if accepted < n_random:
        print(f"  Note: only {accepted} feasible random portfolios found "
              f"(constraints are tight). Plot will use these.")
        results = results[:, :accepted]

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(results[0] * 100, results[1] * 100,
                    c=results[2], cmap="viridis", alpha=0.5, s=8)
    ax.scatter(stats_sharpe[1] * 100, stats_sharpe[0] * 100,
               marker="*", s=400, color="red", edgecolors="black", label="Max Sharpe")
    ax.scatter(stats_minvol[1] * 100, stats_minvol[0] * 100,
               marker="*", s=400, color="blue", edgecolors="black", label="Min Volatility")
    plt.colorbar(sc, label="Sharpe Ratio")
    ax.set_xlabel("Risk (annual volatility, %)")
    ax.set_ylabel("Return (annual, %)")
    ax.set_title(f"Markowitz Efficient Frontier (weights in [{min_w*100:.0f}%, {max_w*100:.0f}%])")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("efficient_frontier.png", dpi=120)
    plt.close()
    print("  Saved: efficient_frontier.png")


# ----------------------------- MAIN ----------------------------- #

def main():
    tickers, period, quantities = get_user_input()
    prices = download_data(tickers, period)

    available = [t for t in tickers if t in prices.columns]
    if len(available) < 2:
        print("Error: fewer than 2 tickers after filtering.")
        sys.exit(1)

    returns = calculate_returns(prices)

    show_correlation(returns, available)

    if BENCHMARK in returns.columns:
        calculate_betas(returns, available)
    else:
        print("\n[3/4] S&P 500 failed to download — Beta not calculated.")

    current_data = None
    if quantities:
        quantities = {t: q for t, q in quantities.items() if t in available}
        current_data = analyze_current_portfolio(prices, returns, available, quantities)

    w_sharpe, w_minvol = run_markowitz(returns, available)

    if current_data:
        current_weights, total_value, latest_prices = current_data
        print("\n" + "=" * 60)
        print("  HOW TO REBALANCE YOUR PORTFOLIO")
        print("=" * 60)
        show_rebalancing(current_weights, w_sharpe, total_value, latest_prices,
                         available, "MAX SHARPE portfolio")
        show_rebalancing(current_weights, w_minvol, total_value, latest_prices,
                         available, "MIN VOLATILITY portfolio")

    print("\n" + "=" * 60)
    print("Done! Charts saved in current folder.")
    print("=" * 60)


if __name__ == "__main__":
    main()