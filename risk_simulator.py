"""
Risk Simulator — portfolio risk analysis tool.

Features:
  1. Monte Carlo simulation: 10,000 possible 1-year-ahead price paths,
     plotted as a fan chart.
  2. Value at Risk (VaR) at 95% and 99% confidence levels,
     plus Conditional VaR (Expected Shortfall).
  3. Black Swan stress tests: replays historical crises
     (COVID-19 crash, 2008 financial crisis, dot-com bust)
     against the user's current portfolio.
  4. Maximum drawdown analysis with recovery time.

Usage:  python3 risk_simulator.py
"""

import sys
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


# ----------------------------- CONFIG ----------------------------- #

N_SIMULATIONS = 10_000
DAYS_FORWARD = 252          # 1 trading year
DEFAULT_INITIAL = 10_000    # default portfolio value in USD
HISTORY_PERIOD = "5y"       # how much history to use for statistics

CRISIS_PERIODS = {
    "COVID-19 Crash":       ("2020-02-19", "2020-03-23"),
    "Global Financial Crisis (2008)": ("2007-10-09", "2009-03-09"),
    "Dot-com Bust":         ("2000-03-24", "2002-10-09"),
}


# ----------------------------- USER INPUT ----------------------------- #

def get_user_input():
    print("=" * 60)
    print("  PORTFOLIO RISK SIMULATOR")
    print("=" * 60)
    print("\nEnter tickers separated by commas.")
    print("Example: AAPL, MSFT, TSLA, BTC-USD")
    raw = input("> ").strip()
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]

    if not tickers:
        print("Error: at least one ticker required.")
        sys.exit(1)

    print(f"\nInitial portfolio value in USD (Enter = ${DEFAULT_INITIAL:,}):")
    raw_v = input("> ").strip()
    try:
        initial = float(raw_v) if raw_v else DEFAULT_INITIAL
    except ValueError:
        print(f"  Not a valid number, using ${DEFAULT_INITIAL:,}.")
        initial = DEFAULT_INITIAL

    print("\nWeights: equal split or custom? (e/c, Enter = equal):")
    answer = input("> ").strip().lower()

    if answer == "c":
        weights = {}
        print("Enter weight in % for each ticker (will be normalized to sum to 100%):")
        for t in tickers:
            while True:
                raw_w = input(f"  {t} > ").strip()
                try:
                    weights[t] = float(raw_w) / 100
                    break
                except ValueError:
                    print("    Not a valid number, try again.")
        total = sum(weights.values())
        if total <= 0:
            print("  Sum of weights is zero — falling back to equal weights.")
            weights = {t: 1 / len(tickers) for t in tickers}
        else:
            weights = {t: w / total for t, w in weights.items()}
    else:
        n = len(tickers)
        weights = {t: 1 / n for t in tickers}

    return tickers, weights, initial


# ----------------------------- DATA DOWNLOAD ----------------------------- #

def download_data(tickers, period=HISTORY_PERIOD):
    print(f"\nDownloading {period} of price history...")
    data = yf.download(tickers, period=period, progress=False, auto_adjust=True)

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna(axis=1, how="all").dropna()
    if prices.empty:
        print("Error: failed to download data. Check ticker symbols.")
        sys.exit(1)

    available = list(prices.columns)
    missing = [t for t in tickers if t not in available]
    if missing:
        print(f"  Warning: no data for {missing}, excluded.")
    print(f"  Loaded {len(prices)} trading days for {len(available)} tickers.")
    return prices, available


def portfolio_daily_returns(prices, weights, tickers):
    """Daily portfolio simple returns based on fixed weights (assumes rebalancing)."""
    returns = (prices[tickers] / prices[tickers].shift(1) - 1).dropna()
    w_array = np.array([weights[t] for t in tickers])
    return returns.dot(w_array)


# ----------------------------- 1) MONTE CARLO ----------------------------- #

def monte_carlo_simulation(p_returns, initial_value):
    print(f"\n[1/4] Monte Carlo simulation: {N_SIMULATIONS:,} paths, {DAYS_FORWARD} days ahead")
    print("-" * 60)

    # Use log returns for stable compounding
    log_returns = np.log(1 + p_returns)
    mu = log_returns.mean()
    sigma = log_returns.std()

    rng = np.random.default_rng(42)
    sim_log_returns = rng.normal(mu, sigma, size=(DAYS_FORWARD, N_SIMULATIONS))
    price_paths = initial_value * np.exp(np.cumsum(sim_log_returns, axis=0))

    final = price_paths[-1, :]
    p5, p25, p50, p75, p95 = np.percentile(final, [5, 25, 50, 75, 95])

    print(f"  Predicted portfolio value in 1 year:")
    print(f"    Worst-case  (5th pct): ${p5:>12,.0f}   ({(p5/initial_value - 1)*100:+.1f}%)")
    print(f"    Low         (25th):    ${p25:>12,.0f}   ({(p25/initial_value - 1)*100:+.1f}%)")
    print(f"    Median:                ${p50:>12,.0f}   ({(p50/initial_value - 1)*100:+.1f}%)")
    print(f"    High        (75th):    ${p75:>12,.0f}   ({(p75/initial_value - 1)*100:+.1f}%)")
    print(f"    Best-case   (95th):    ${p95:>12,.0f}   ({(p95/initial_value - 1)*100:+.1f}%)")

    prob_loss = (final < initial_value).mean()
    print(f"\n  Probability of being below starting value in 1 year: {prob_loss*100:.1f}%")

    plot_fan_chart(price_paths, initial_value)


def plot_fan_chart(price_paths, initial_value):
    days = np.arange(DAYS_FORWARD)
    pcts = np.percentile(price_paths, [5, 25, 50, 75, 95], axis=1)

    fig, ax = plt.subplots(figsize=(12, 7))

    # Sample of individual paths in background
    rng = np.random.default_rng(0)
    sample = rng.choice(N_SIMULATIONS, size=200, replace=False)
    for i in sample:
        ax.plot(days, price_paths[:, i], color="gray", alpha=0.05, linewidth=0.5)

    ax.fill_between(days, pcts[0], pcts[4], alpha=0.20, color="steelblue", label="5–95% range")
    ax.fill_between(days, pcts[1], pcts[3], alpha=0.35, color="steelblue", label="25–75% range")
    ax.plot(days, pcts[2], color="darkblue", linewidth=2, label="Median path")
    ax.axhline(initial_value, color="black", linestyle="--", alpha=0.6, label="Starting value")

    ax.set_xlabel("Days from today")
    ax.set_ylabel("Portfolio value ($)")
    ax.set_title(f"Monte Carlo Simulation — {N_SIMULATIONS:,} scenarios, 1 year ahead")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("monte_carlo_fan.png", dpi=120)
    plt.close()
    print("  Saved: monte_carlo_fan.png")


# ----------------------------- 2) VALUE AT RISK ----------------------------- #

def calculate_var(p_returns, initial_value):
    print("\n[2/4] Value at Risk (historical method)")
    print("-" * 60)

    var_95 = np.percentile(p_returns, 5)
    var_99 = np.percentile(p_returns, 1)

    cvar_95 = p_returns[p_returns <= var_95].mean()
    cvar_99 = p_returns[p_returns <= var_99].mean()

    print(f"  Daily VaR — the maximum loss you can expect in a single day:")
    print(f"    VaR 95%: in 95% of days, loss will NOT exceed "
          f"{abs(var_95)*100:.2f}% (${abs(var_95)*initial_value:,.0f})")
    print(f"    VaR 99%: in 99% of days, loss will NOT exceed "
          f"{abs(var_99)*100:.2f}% (${abs(var_99)*initial_value:,.0f})")

    print(f"\n  CVaR (average loss WHEN VaR is exceeded — your 'really bad day'):")
    print(f"    CVaR 95%: average loss in the worst 5% of days: "
          f"{abs(cvar_95)*100:.2f}% (${abs(cvar_95)*initial_value:,.0f})")
    print(f"    CVaR 99%: average loss in the worst 1% of days: "
          f"{abs(cvar_99)*100:.2f}% (${abs(cvar_99)*initial_value:,.0f})")


# ----------------------------- 3) BLACK SWAN STRESS TEST ----------------------------- #

def stress_test(tickers, weights, initial_value):
    print("\n[3/4] Black Swan Stress Tests")
    print("-" * 60)
    print("  Replaying past crises against YOUR current portfolio:")

    for crisis_name, (start, end) in CRISIS_PERIODS.items():
        print(f"\n  ──  {crisis_name}  ({start} → {end})")

        try:
            data = yf.download(tickers, start=start, end=end,
                               progress=False, auto_adjust=True)
        except Exception as e:
            print(f"    Could not download data: {e}")
            continue

        if isinstance(data.columns, pd.MultiIndex):
            prices = data["Close"]
        else:
            prices = data[["Close"]].rename(columns={"Close": tickers[0]})

        prices = prices.dropna(axis=1, how="all").dropna()
        avail = [t for t in tickers if t in prices.columns]
        missing = [t for t in tickers if t not in prices.columns]

        if not avail:
            print(f"    No data — none of your tickers existed in this period.")
            continue

        if missing:
            print(f"    Note: no data for {missing} (didn't exist yet) — "
                  "remaining weights renormalized.")

        # Per-ticker return during crisis
        crisis_ret = {t: prices[t].iloc[-1] / prices[t].iloc[0] - 1 for t in avail}

        # Rescale weights to only available tickers
        weight_sum = sum(weights[t] for t in avail)
        scaled = {t: weights[t] / weight_sum for t in avail}

        port_ret = sum(scaled[t] * crisis_ret[t] for t in avail)
        final = initial_value * (1 + port_ret)
        loss = initial_value - final

        print(f"    Per-ticker performance:")
        for t in avail:
            print(f"      {t:<10} {crisis_ret[t]*100:+7.2f}%   (weight {scaled[t]*100:.1f}%)")

        verdict = "GAIN" if port_ret >= 0 else "LOSS"
        print(f"    Portfolio return: {port_ret*100:+.2f}%   ({verdict})")
        print(f"    Portfolio value:  ${initial_value:,.0f} → ${final:,.0f}")
        if loss > 0:
            print(f"    You would lose:   ${loss:,.0f}")


# ----------------------------- 4) MAX DRAWDOWN ----------------------------- #

def max_drawdown(p_returns):
    print("\n[4/4] Maximum Drawdown Analysis")
    print("-" * 60)

    wealth = (1 + p_returns).cumprod()
    running_max = wealth.cummax()
    drawdown = (wealth - running_max) / running_max

    max_dd = drawdown.min()
    trough_date = drawdown.idxmin()
    peak_date = wealth.loc[:trough_date].idxmax()
    peak_value = wealth.loc[peak_date]

    drop_days = (trough_date - peak_date).days

    print(f"  Maximum drawdown: {max_dd*100:.2f}%")
    print(f"  Peak date:        {peak_date.date()}")
    print(f"  Trough date:      {trough_date.date()}")
    print(f"  Time to bottom:   {drop_days} days  ({drop_days/30.4:.1f} months)")

    after = wealth.loc[trough_date:]
    recovery = after[after >= peak_value]
    if len(recovery) > 0:
        rec_date = recovery.index[0]
        rec_days = (rec_date - trough_date).days
        total_days = (rec_date - peak_date).days
        print(f"  Recovery date:    {rec_date.date()}")
        print(f"  Time to recover:  {rec_days} days  ({rec_days/30.4:.1f} months) from trough")
        print(f"  Full cycle:       {total_days} days  ({total_days/365.25:.2f} years)")
    else:
        days_since = (wealth.index[-1] - trough_date).days
        print(f"  Recovery date:    NOT YET RECOVERED")
        print(f"  Days since trough: {days_since} days  ({days_since/30.4:.1f} months)")

    # Plot drawdown
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(drawdown.index, drawdown.values * 100, 0,
                    color="red", alpha=0.3)
    ax.plot(drawdown.index, drawdown.values * 100, color="darkred", linewidth=1)
    ax.axhline(max_dd * 100, color="red", linestyle="--", alpha=0.6,
               label=f"Max DD: {max_dd*100:.2f}%")
    ax.axvline(peak_date, color="green", linestyle=":", alpha=0.5, label="Peak")
    ax.axvline(trough_date, color="black", linestyle=":", alpha=0.5, label="Trough")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Portfolio Drawdown History")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("drawdown.png", dpi=120)
    plt.close()
    print("  Saved: drawdown.png")


# ----------------------------- MAIN ----------------------------- #

def main():
    tickers, weights, initial = get_user_input()
    prices, available = download_data(tickers)

    # Restrict weights to available tickers
    weights = {t: w for t, w in weights.items() if t in available}
    s = sum(weights.values())
    if s == 0:
        print("Error: no usable weights left.")
        sys.exit(1)
    weights = {t: w / s for t, w in weights.items()}

    print(f"\nUsing portfolio:")
    for t, w in weights.items():
        print(f"  {t:<10} {w*100:6.2f}%")
    print(f"  Initial value: ${initial:,.0f}")

    p_returns = portfolio_daily_returns(prices, weights, available)

    monte_carlo_simulation(p_returns, initial)
    calculate_var(p_returns, initial)
    stress_test(available, weights, initial)
    max_drawdown(p_returns)

    print("\n" + "=" * 60)
    print("Done! Charts saved: monte_carlo_fan.png, drawdown.png")
    print("=" * 60)


if __name__ == "__main__":
    main()