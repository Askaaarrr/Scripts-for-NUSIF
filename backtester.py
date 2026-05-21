"""
Backtester — test trading strategies on historical data.

Tests three built-in strategies against buy-and-hold:
  1. SMA Crossover     — long when fast SMA > slow SMA (trend-following)
  2. RSI Mean Reversion — long when oversold, exit when overbought
  3. Momentum          — long when trailing N-day return is positive

Execution model (no look-ahead bias):
  - Signal computed using data through close of day t.
  - Position taken on day t+1 (we cannot trade at a price we haven't seen yet).
  - Implemented via position = signal.shift(1).

Costs:
  - Commission applied each time the position changes.
  - Slippage is folded into commission for simplicity.

Usage:  python3 backtester.py
"""

import sys
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


# ----------------------------- CONFIG ----------------------------- #

RISK_FREE_RATE = 0.04
TRADING_DAYS = 252
DEFAULT_COMMISSION = 0.0005   # 0.05% per trade (typical retail broker)


# ----------------------------- USER INPUT ----------------------------- #

def get_user_input():
    print("=" * 60)
    print("  STRATEGY BACKTESTER")
    print("=" * 60)
    print("\nEnter a single ticker symbol.")
    print("Example: SPY, AAPL, NVDA, BTC-USD")
    ticker = input("> ").strip().upper()
    if not ticker:
        print("Error: ticker required.")
        sys.exit(1)

    print("\nPeriod of history (Enter = 10y):")
    print("Options: 5y, 10y, 15y, 20y, max")
    period = input("> ").strip() or "10y"

    print("\nPick a strategy to test:")
    print("  1. SMA Crossover         (golden cross / death cross)")
    print("  2. RSI Mean Reversion    (buy oversold, sell overbought)")
    print("  3. Momentum              (long if last N days are up)")
    while True:
        raw = input("> ").strip()
        if raw in ("1", "2", "3"):
            strategy_id = int(raw)
            break
        print("  Please enter 1, 2, or 3.")

    params = {}
    if strategy_id == 1:
        print("\nSMA Crossover parameters:")
        params["fast"] = _ask_int("Fast SMA length (Enter = 50)", 50)
        params["slow"] = _ask_int("Slow SMA length (Enter = 200)", 200)
        if params["fast"] >= params["slow"]:
            print("  Note: fast >= slow doesn't make sense, swapping.")
            params["fast"], params["slow"] = params["slow"], params["fast"]
    elif strategy_id == 2:
        print("\nRSI parameters:")
        params["period"] = _ask_int("RSI period (Enter = 14)", 14)
        params["oversold"] = _ask_int("Oversold threshold (Enter = 30)", 30)
        params["overbought"] = _ask_int("Overbought threshold (Enter = 70)", 70)
    elif strategy_id == 3:
        print("\nMomentum parameters:")
        params["lookback"] = _ask_int("Lookback days (Enter = 63 = ~3 months)", 63)

    print(f"\nCommission per trade in % (Enter = {DEFAULT_COMMISSION*100:.2f}%):")
    raw = input("> ").strip()
    try:
        commission = float(raw) / 100 if raw else DEFAULT_COMMISSION
    except ValueError:
        commission = DEFAULT_COMMISSION

    return ticker, period, strategy_id, params, commission


def _ask_int(prompt, default):
    raw = input(f"  {prompt}: ").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"    Not a valid number, using default {default}.")
        return default


# ----------------------------- DATA ----------------------------- #

def download_data(ticker, period):
    print(f"\nDownloading {period} of price history for {ticker}...")
    data = yf.download(ticker, period=period, progress=False, auto_adjust=True)

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.dropna()
    if data.empty or "Close" not in data.columns:
        print(f"Error: failed to download data for {ticker}.")
        sys.exit(1)

    print(f"  Loaded {len(data)} trading days "
          f"({data.index[0].date()} → {data.index[-1].date()})")
    return data["Close"]


# ----------------------------- STRATEGIES ----------------------------- #
# Each strategy function returns a Series of 0/1 indicating desired position
# (1 = long, 0 = cash). NO look-ahead: signal at day t uses only data up to t.

def signal_buy_hold(prices):
    return pd.Series(1, index=prices.index)


def signal_sma_crossover(prices, fast=50, slow=200):
    sma_fast = prices.rolling(fast).mean()
    sma_slow = prices.rolling(slow).mean()
    return (sma_fast > sma_slow).astype(int)


def calculate_rsi(prices, period=14):
    """Wilder's RSI."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    # Use Wilder's smoothing (equivalent to EMA with alpha=1/period)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)
    return rsi


def signal_rsi(prices, period=14, oversold=30, overbought=70):
    """Long when RSI crosses below `oversold`; exit when RSI crosses above `overbought`."""
    rsi = calculate_rsi(prices, period)
    buy = (rsi < oversold) & (rsi.shift(1) >= oversold)
    sell = (rsi > overbought) & (rsi.shift(1) <= overbought)

    sig = pd.Series(np.nan, index=prices.index)
    sig[buy] = 1
    sig[sell] = 0
    sig = sig.ffill().fillna(0).astype(int)
    return sig


def signal_momentum(prices, lookback=63):
    """Long when trailing `lookback`-day return is positive."""
    trailing_return = prices / prices.shift(lookback) - 1
    return (trailing_return > 0).astype(int).fillna(0)


# ----------------------------- BACKTEST ENGINE ----------------------------- #

def backtest(prices, signal, commission_rate=DEFAULT_COMMISSION):
    """Run the strategy and return a DataFrame with equity curves and trades."""
    daily_ret = (prices / prices.shift(1) - 1).fillna(0)

    # Position on day t = signal from day t-1 (no look-ahead).
    position = signal.shift(1).fillna(0)

    # Strategy gross return: position * market return
    strat_ret_gross = position * daily_ret

    # Commission charged whenever position changes (entry OR exit)
    pos_change = position.diff().fillna(position.iloc[0]).abs()
    commission_drag = pos_change * commission_rate

    # Net strategy return
    strat_ret_net = strat_ret_gross - commission_drag

    equity_strategy = (1 + strat_ret_net).cumprod()
    equity_buyhold = (1 + daily_ret).cumprod()

    return pd.DataFrame({
        "price": prices,
        "signal": signal,
        "position": position,
        "daily_return": daily_ret,
        "strategy_return": strat_ret_net,
        "equity_strategy": equity_strategy,
        "equity_buyhold": equity_buyhold,
        "pos_change": pos_change,
    })


# ----------------------------- METRICS ----------------------------- #

def metrics(equity, daily_ret, pos_change, label):
    total_return = equity.iloc[-1] - 1
    n_years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = equity.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else 0.0

    ann_vol = daily_ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = (cagr - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0.0

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_dd = drawdown.min()

    n_entries = int((pos_change.diff().fillna(0) > 0).sum())
    # Simpler: count rising edges in position
    if "position" in pos_change.index.names if hasattr(pos_change.index, "names") else False:
        pass
    # Recompute n_entries cleanly:
    return {
        "label": label,
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
    }


def calculate_all_metrics(result):
    """Compute metrics for both strategy and buy-and-hold."""
    # Strategy
    strat = {
        "label": "Strategy",
        "total_return": result["equity_strategy"].iloc[-1] - 1,
        "ann_vol": result["strategy_return"].std() * np.sqrt(TRADING_DAYS),
    }
    n_years = (result.index[-1] - result.index[0]).days / 365.25
    strat["cagr"] = result["equity_strategy"].iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else 0
    strat["sharpe"] = (strat["cagr"] - RISK_FREE_RATE) / strat["ann_vol"] if strat["ann_vol"] > 0 else 0
    rm = result["equity_strategy"].cummax()
    strat["max_dd"] = ((result["equity_strategy"] - rm) / rm).min()

    # Number of round trips (entries into long position)
    pos = result["position"]
    n_entries = int(((pos.diff() > 0)).sum())
    strat["n_trades"] = n_entries
    strat["time_in_market"] = (pos > 0).mean()

    # Buy-and-hold
    bh = {
        "label": "Buy & Hold",
        "total_return": result["equity_buyhold"].iloc[-1] - 1,
        "ann_vol": result["daily_return"].std() * np.sqrt(TRADING_DAYS),
    }
    bh["cagr"] = result["equity_buyhold"].iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else 0
    bh["sharpe"] = (bh["cagr"] - RISK_FREE_RATE) / bh["ann_vol"] if bh["ann_vol"] > 0 else 0
    rm = result["equity_buyhold"].cummax()
    bh["max_dd"] = ((result["equity_buyhold"] - rm) / rm).min()
    bh["n_trades"] = 0
    bh["time_in_market"] = 1.0

    return strat, bh


def print_results(strat, bh, ticker, strategy_name, n_years):
    print("\n" + "=" * 60)
    print(f"  RESULTS — {strategy_name} on {ticker}")
    print(f"  Period: {n_years:.2f} years")
    print("=" * 60)

    def fmt_pct(x): return f"{x * 100:+.2f}%"
    def fmt_pp(x): return f"{x * 100:+.2f} pp"

    rows = [
        ("Total Return",      fmt_pct(strat["total_return"]),  fmt_pct(bh["total_return"]),
         fmt_pp(strat["total_return"] - bh["total_return"])),
        ("CAGR",              fmt_pct(strat["cagr"]),           fmt_pct(bh["cagr"]),
         fmt_pp(strat["cagr"] - bh["cagr"])),
        ("Volatility (ann.)", f"{strat['ann_vol']*100:.2f}%",   f"{bh['ann_vol']*100:.2f}%",
         f"{(strat['ann_vol'] - bh['ann_vol'])*100:+.2f} pp"),
        ("Sharpe Ratio",      f"{strat['sharpe']:.3f}",          f"{bh['sharpe']:.3f}",
         f"{strat['sharpe'] - bh['sharpe']:+.3f}"),
        ("Max Drawdown",      f"{strat['max_dd']*100:.2f}%",     f"{bh['max_dd']*100:.2f}%",
         f"{(strat['max_dd'] - bh['max_dd'])*100:+.2f} pp"),
        ("Round-trip Trades", f"{strat['n_trades']}",            f"{bh['n_trades']}",
         "—"),
        ("Time in Market",    f"{strat['time_in_market']*100:.1f}%",
         f"{bh['time_in_market']*100:.1f}%", "—"),
    ]

    print(f"  {'Metric':<22}{'Strategy':>14}{'Buy & Hold':>14}{'Delta':>12}")
    print("  " + "-" * 58)
    for name, s, b, d in rows:
        print(f"  {name:<22}{s:>14}{b:>14}{d:>12}")

    # Verdict
    print()
    if strat["sharpe"] > bh["sharpe"]:
        print(f"  ✓ Strategy has BETTER risk-adjusted return than buy-and-hold.")
    else:
        print(f"  ✗ Strategy is WORSE risk-adjusted than buy-and-hold.")
    if strat["max_dd"] > bh["max_dd"]:  # less negative = smaller drawdown
        print(f"  ✓ Strategy has SMALLER max drawdown.")
    else:
        print(f"  ✗ Strategy has LARGER max drawdown.")


# ----------------------------- CHARTS ----------------------------- #

def plot_results(result, strategy_name, ticker):
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1]})

    # Panel 1: Price with entry/exit markers
    ax = axes[0]
    ax.plot(result.index, result["price"], color="black", linewidth=1, label="Price")

    pos = result["position"]
    entries = result.index[(pos.diff() > 0)]
    exits   = result.index[(pos.diff() < 0)]
    ax.scatter(entries, result.loc[entries, "price"],
               marker="^", color="green", s=50, label="Entry", zorder=5)
    ax.scatter(exits, result.loc[exits, "price"],
               marker="v", color="red", s=50, label="Exit", zorder=5)

    # Shade periods when in position
    in_pos = pos > 0
    ax.fill_between(result.index, result["price"].min(), result["price"].max(),
                    where=in_pos, alpha=0.08, color="green", step="post")

    ax.set_ylabel("Price ($)")
    ax.set_title(f"{ticker} — {strategy_name}")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    # Panel 2: Equity curves
    ax = axes[1]
    ax.plot(result.index, result["equity_strategy"], label="Strategy", color="steelblue", linewidth=1.8)
    ax.plot(result.index, result["equity_buyhold"], label="Buy & Hold", color="gray", linewidth=1.5, linestyle="--")
    ax.axhline(1.0, color="black", linewidth=0.5, alpha=0.5)
    ax.set_ylabel("Equity (×starting value)")
    ax.set_title("Equity Curves (log scale)")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 3: Drawdowns
    ax = axes[2]
    rm_s = result["equity_strategy"].cummax()
    dd_s = (result["equity_strategy"] - rm_s) / rm_s
    rm_b = result["equity_buyhold"].cummax()
    dd_b = (result["equity_buyhold"] - rm_b) / rm_b
    ax.fill_between(result.index, dd_s * 100, 0, color="steelblue", alpha=0.4, label="Strategy DD")
    ax.fill_between(result.index, dd_b * 100, 0, color="gray", alpha=0.3, label="Buy & Hold DD")
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.set_title("Drawdowns")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("backtest_results.png", dpi=120)
    plt.close()
    print("\n  Saved: backtest_results.png")


# ----------------------------- MAIN ----------------------------- #

def main():
    ticker, period, strategy_id, params, commission = get_user_input()
    prices = download_data(ticker, period)

    # Build signal
    if strategy_id == 1:
        signal = signal_sma_crossover(prices, **params)
        strategy_name = f"SMA Crossover ({params['fast']}/{params['slow']})"
    elif strategy_id == 2:
        signal = signal_rsi(prices, **params)
        strategy_name = (f"RSI Mean Reversion "
                         f"({params['period']}, {params['oversold']}/{params['overbought']})")
    elif strategy_id == 3:
        signal = signal_momentum(prices, **params)
        strategy_name = f"Momentum ({params['lookback']}d)"

    print(f"\nRunning backtest:  {strategy_name}")
    print(f"Commission per trade: {commission*100:.3f}%")

    result = backtest(prices, signal, commission_rate=commission)

    strat, bh = calculate_all_metrics(result)
    n_years = (result.index[-1] - result.index[0]).days / 365.25
    print_results(strat, bh, ticker, strategy_name, n_years)

    plot_results(result, strategy_name, ticker)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()