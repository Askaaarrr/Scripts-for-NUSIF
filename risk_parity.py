"""
Risk Parity Portfolio Construction.

Builds and compares four portfolios that do NOT rely on historical mean
returns (the noisy input that makes Markowitz unstable):

  1. Equal Weights (1/N)           — naive baseline
  2. Inverse Volatility             — naive risk parity (weight ∝ 1/σ)
  3. Risk Parity (true)             — equal RISK contribution from each asset
  4. Min Variance                   — convex optimization to minimize σ_p

Risk parity intuition:
  In an equal-weight portfolio of stocks + bonds, stocks usually dominate
  total risk (because they're more volatile). Risk parity rebalances so
  that each asset contributes the SAME amount of risk. Bonds usually get
  much higher weight, stocks lower — that's the foundation of "All Weather"
  type portfolios.

Math:
  Marginal risk contribution of asset i:  MRCᵢ = (Σw)ᵢ / σ_p
  Total risk contribution:                TRCᵢ = wᵢ × MRCᵢ
  Risk parity:                            TRCᵢ = σ_p / N   for all i

Usage:  python3 risk_parity.py
"""

import sys
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize


TRADING_DAYS = 252
RISK_FREE_RATE = 0.04


# ----------------------------- USER INPUT ----------------------------- #

def get_user_input():
    print("=" * 60)
    print("  RISK PARITY PORTFOLIO BUILDER")
    print("=" * 60)
    print("\nEnter tickers separated by commas.")
    print("Suggestion: include a mix of asset classes for the most")
    print("interesting comparison.")
    print("Example: SPY, QQQ, IWM, TLT, GLD")
    print("         (stocks + small-cap + long bonds + gold)")
    raw = input("> ").strip()
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]

    if len(tickers) < 2:
        print("Error: minimum 2 tickers required.")
        sys.exit(1)

    print("\nPeriod (Enter = 5y):")
    print("Options: 3y, 5y, 10y, max")
    period = input("> ").strip() or "5y"

    return tickers, period


# ----------------------------- DATA ----------------------------- #

def download_data(tickers, period):
    print(f"\nDownloading {period} of price history...")
    data = yf.download(tickers, period=period, progress=False, auto_adjust=True)

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna(axis=1, how="all").dropna()
    if prices.empty:
        print("Error: failed to download data.")
        sys.exit(1)

    available = list(prices.columns)
    missing = [t for t in tickers if t not in available]
    if missing:
        print(f"  Warning: no data for {missing}, excluded.")
    print(f"  Loaded {len(prices)} trading days for {len(available)} assets.")
    return prices, available


# ----------------------------- METHODS ----------------------------- #

def equal_weights(n):
    """1/N portfolio — naive baseline."""
    return np.array([1.0 / n] * n)


def inverse_vol_weights(cov_matrix):
    """Naive risk parity: weight inversely proportional to individual volatility.

    Ignores correlations between assets. Quick to compute but
    suboptimal when assets are correlated.
    """
    vols = np.sqrt(np.diag(cov_matrix))
    raw = 1.0 / vols
    return raw / raw.sum()


def risk_contributions(weights, cov_matrix):
    """Return the dollar-risk contributions of each asset."""
    portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
    marginal = cov_matrix @ weights / portfolio_vol
    return weights * marginal  # TRC_i, sums to portfolio_vol


def risk_parity_weights(cov_matrix, max_iter=500):
    """True risk parity: numerically find weights such that all TRCᵢ are equal."""
    n = cov_matrix.shape[0]

    def objective(w):
        # Minimize sum of squared differences between TRCs.
        rc = risk_contributions(w, cov_matrix)
        target = rc.mean()
        return np.sum((rc - target) ** 2)

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((1e-4, 1.0) for _ in range(n))    # tiny floor avoids /0
    x0 = np.array([1.0 / n] * n)

    result = minimize(
        objective, x0, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"ftol": 1e-12, "maxiter": max_iter},
    )
    if not result.success:
        print(f"  Warning: risk parity did not converge cleanly ({result.message}).")
    return result.x


def min_variance_weights(cov_matrix):
    """Portfolio with minimum variance — uses only covariance, no expected returns."""
    n = cov_matrix.shape[0]

    def objective(w):
        return w @ cov_matrix @ w

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    x0 = np.array([1.0 / n] * n)

    result = minimize(objective, x0, method="SLSQP",
                      bounds=bounds, constraints=constraints)
    return result.x


# ----------------------------- DISPLAY ----------------------------- #

def portfolio_stats_full(weights, mean_daily, cov_daily):
    """Return (annual_return, annual_vol, sharpe, risk_contribs_pct)."""
    port_vol_daily = np.sqrt(weights @ cov_daily @ weights)
    port_vol_ann = port_vol_daily * np.sqrt(TRADING_DAYS)

    port_ret_daily = mean_daily @ weights
    port_ret_ann = port_ret_daily * TRADING_DAYS

    sharpe = (port_ret_ann - RISK_FREE_RATE) / port_vol_ann if port_vol_ann > 0 else 0

    rc = risk_contributions(weights, cov_daily)
    rc_pct = rc / port_vol_daily * 100   # as % of total portfolio risk

    return port_ret_ann, port_vol_ann, sharpe, rc_pct


def print_portfolio(name, weights, tickers, mean_daily, cov_daily):
    ret, vol, sharpe, rc_pct = portfolio_stats_full(weights, mean_daily, cov_daily)
    print(f"\n──  {name}  ──")
    print(f"  Annual return:      {ret*100:+.2f}%")
    print(f"  Annual volatility:  {vol*100:.2f}%")
    print(f"  Sharpe ratio:       {sharpe:.3f}")
    print(f"\n  {'Ticker':<10}{'Weight':>10}{'Risk Contrib %':>18}")
    print("  " + "-" * 38)
    for i, t in enumerate(tickers):
        print(f"  {t:<10}{weights[i]*100:>9.2f}%{rc_pct[i]:>17.2f}%")


# ----------------------------- VISUALIZATION ----------------------------- #

def plot_comparison(tickers, methods_w, methods_rc, equity_curves):
    """Three panels: weights, risk contributions, backtested equity curves."""
    method_names = list(methods_w.keys())
    n_tickers = len(tickers)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_tickers, 10)))[:n_tickers]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: Weights
    ax = axes[0]
    bottom = np.zeros(len(method_names))
    for i, t in enumerate(tickers):
        vals = np.array([methods_w[m][i] * 100 for m in method_names])
        ax.bar(method_names, vals, bottom=bottom, label=t, color=colors[i],
               edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.set_ylabel("Weight (%)")
    ax.set_title("Portfolio Weights")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, alpha=0.3, axis="y")

    # Panel 2: Risk Contributions
    ax = axes[1]
    bottom = np.zeros(len(method_names))
    for i, t in enumerate(tickers):
        vals = np.array([methods_rc[m][i] for m in method_names])
        ax.bar(method_names, vals, bottom=bottom, label=t, color=colors[i],
               edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.set_ylabel("Risk Contribution (%)")
    ax.set_title("Risk Contribution by Asset")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    # Panel 3: Equity Curves
    ax = axes[2]
    for name, equity in equity_curves.items():
        ax.plot(equity.index, equity.values, label=name, linewidth=1.5)
    ax.axhline(1.0, color="black", linewidth=0.5, alpha=0.5)
    ax.set_ylabel("Equity (×starting value)")
    ax.set_xlabel("Date")
    ax.set_title("Backtested Equity Curves\n(static weights, daily rebal)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    plt.tight_layout()
    plt.savefig("risk_parity_comparison.png", dpi=120)
    plt.close()
    print("\n  Saved: risk_parity_comparison.png")


def backtest_static_weights(returns, weights):
    """Backtest portfolio with constant weights (daily rebal). Returns equity series."""
    portfolio_returns = returns.values @ weights
    equity = pd.Series(np.cumprod(1 + portfolio_returns), index=returns.index)
    # Normalize to start at 1.0
    return equity / equity.iloc[0] if equity.iloc[0] != 0 else equity


# ----------------------------- MAIN ----------------------------- #

def main():
    tickers_input, period = get_user_input()
    prices, available = download_data(tickers_input, period)

    if len(available) < 2:
        print("Error: need at least 2 tickers after filtering.")
        sys.exit(1)

    returns = (prices[available] / prices[available].shift(1) - 1).dropna()
    mean_daily = returns.mean().values
    cov_daily = returns.cov().values

    n = len(available)

    print(f"\nBuilding 4 portfolios on {n} assets...")

    # Compute all methods
    methods_w = {
        "Equal (1/N)":     equal_weights(n),
        "Inverse Vol":     inverse_vol_weights(cov_daily),
        "Risk Parity":     risk_parity_weights(cov_daily),
        "Min Variance":    min_variance_weights(cov_daily),
    }

    # Print details
    for name, w in methods_w.items():
        print_portfolio(name, w, available, mean_daily, cov_daily)

    # Risk contributions for plotting
    methods_rc = {}
    for name, w in methods_w.items():
        _, vol_ann, _, rc_pct = portfolio_stats_full(w, mean_daily, cov_daily)
        methods_rc[name] = rc_pct

    # Backtest each method
    print("\nBacktesting each method on the same historical period...")
    equity_curves = {
        name: backtest_static_weights(returns, w)
        for name, w in methods_w.items()
    }

    # Summary table comparing all methods
    print("\n" + "=" * 60)
    print("  COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Method':<16}{'Ann Return':>12}{'Ann Vol':>12}{'Sharpe':>10}{'Final $':>12}")
    print("  " + "-" * 56)
    for name, w in methods_w.items():
        ret, vol, sh, _ = portfolio_stats_full(w, mean_daily, cov_daily)
        final = equity_curves[name].iloc[-1]
        print(f"  {name:<16}{ret*100:>11.2f}%{vol*100:>11.2f}%{sh:>10.3f}{final:>11.2f}x")

    plot_comparison(available, methods_w, methods_rc, equity_curves)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()