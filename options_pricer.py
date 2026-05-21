"""
Options Pricer & Analyzer — Black-Scholes pricing, Greeks, and IV smile.

What it does:
  Downloads a real option chain for a given ticker, then for each strike:
    - Computes BS theoretical price using 90-day historical volatility
    - Solves for implied volatility from the actual market mid price
    - Computes all 5 Greeks (Delta, Gamma, Theta, Vega, Rho)
  Plots the volatility smile and Greeks vs strike.

Black-Scholes formulas:
    d1 = [ln(S/K) + (r + σ²/2)·T] / (σ·√T)
    d2 = d1 - σ·√T
    Call = S·N(d1) - K·e^(-rT)·N(d2)
    Put  = K·e^(-rT)·N(-d2) - S·N(-d1)

Greeks are scaled to practical units:
    Delta:  $ change in option per $1 change in stock
    Gamma:  change in delta per $1 change in stock
    Theta:  $ lost per CALENDAR DAY from time decay
    Vega:   $ change per 1 percentage-point change in vol
    Rho:    $ change per 1 percentage-point change in rate

Usage:  python3 options_pricer.py
"""

import sys
import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq


RISK_FREE_RATE = 0.04
TRADING_DAYS = 252
HIST_VOL_WINDOW = 90        # days of returns for historical vol estimate
STRIKE_RANGE = 0.30         # show strikes within ±30% of spot


# ----------------------------- BLACK-SCHOLES CORE ----------------------------- #

def _d1_d2(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S, K, T, r, sigma, option_type):
    """Black-Scholes price for a European call or put."""
    if T <= 0:
        return max(S - K, 0) if option_type == "call" else max(K - S, 0)
    if sigma <= 0:
        # Degenerate: deterministic discounted payoff
        return max(0, S - K * np.exp(-r * T)) if option_type == "call" \
               else max(0, K * np.exp(-r * T) - S)

    d1, d2 = _d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_greeks(S, K, T, r, sigma, option_type):
    """Return dict of Greeks in practical units."""
    if T <= 0 or sigma <= 0:
        return dict(delta=np.nan, gamma=np.nan, theta=np.nan, vega=np.nan, rho=np.nan)

    d1, d2 = _d1_d2(S, K, T, r, sigma)
    pdf_d1 = norm.pdf(d1)
    sqrt_T = np.sqrt(T)

    gamma = pdf_d1 / (S * sigma * sqrt_T)
    vega = S * pdf_d1 * sqrt_T / 100         # per 1 vol-point (1%)

    if option_type == "call":
        delta = norm.cdf(d1)
        theta_annual = (-S * pdf_d1 * sigma / (2 * sqrt_T)
                        - r * K * np.exp(-r * T) * norm.cdf(d2))
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta_annual = (-S * pdf_d1 * sigma / (2 * sqrt_T)
                        + r * K * np.exp(-r * T) * norm.cdf(-d2))
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100

    theta_daily = theta_annual / 365.0       # per calendar day

    return dict(delta=delta, gamma=gamma, theta=theta_daily, vega=vega, rho=rho)


def implied_volatility(market_price, S, K, T, r, option_type):
    """Numerically solve for σ such that BS price equals market price."""
    intrinsic = max(0, (S - K) if option_type == "call" else (K - S))
    if market_price < intrinsic - 0.01:
        return np.nan                        # arbitrage or stale quote

    def diff(sigma):
        return bs_price(S, K, T, r, sigma, option_type) - market_price

    try:
        return brentq(diff, 1e-4, 5.0, xtol=1e-6, maxiter=100)
    except (ValueError, RuntimeError):
        return np.nan


# ----------------------------- DATA ----------------------------- #

def get_user_input():
    print("=" * 60)
    print("  OPTIONS PRICER & ANALYZER — Black-Scholes")
    print("=" * 60)
    print("\nEnter ticker (must have an options market — large US stocks work best).")
    print("Example: AAPL, SPY, NVDA, TSLA, QQQ")
    ticker_str = input("> ").strip().upper()
    if not ticker_str:
        print("Error: ticker required.")
        sys.exit(1)
    return ticker_str


def fetch_stock_data(ticker_str):
    print(f"\nFetching data for {ticker_str}...")
    ticker = yf.Ticker(ticker_str)

    hist = ticker.history(period="6mo", auto_adjust=True)
    if hist.empty:
        print(f"Error: no price data for {ticker_str}.")
        sys.exit(1)

    spot = float(hist["Close"].iloc[-1])

    log_ret = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
    hist_vol = log_ret.tail(HIST_VOL_WINDOW).std() * np.sqrt(TRADING_DAYS)

    try:
        expirations = ticker.options
    except Exception as e:
        print(f"Error fetching option expirations: {e}")
        sys.exit(1)

    if not expirations:
        print(f"Error: no options market for {ticker_str}.")
        sys.exit(1)

    print(f"  Spot price:              ${spot:,.2f}")
    print(f"  {HIST_VOL_WINDOW}-day historical vol:  {hist_vol*100:.2f}% annualized")
    print(f"  Available expirations:   {len(expirations)} dates")

    return ticker, spot, hist_vol, expirations


def pick_expiration(expirations):
    print("\nPick an expiration (Enter = nearest):")
    today = dt.date.today()
    for i, exp in enumerate(expirations[:10]):
        exp_date = dt.datetime.strptime(exp, "%Y-%m-%d").date()
        dte = (exp_date - today).days
        print(f"  {i+1:>2}. {exp}   ({dte} days)")

    raw = input("> ").strip()
    if not raw:
        return expirations[0]
    try:
        idx = int(raw) - 1
        if 0 <= idx < len(expirations):
            return expirations[idx]
    except ValueError:
        pass
    print("  Invalid choice, using nearest expiration.")
    return expirations[0]


# ----------------------------- CHAIN ANALYSIS ----------------------------- #

def analyze_chain(ticker, spot, hist_vol, expiration_str):
    """For each liquid strike, compute BS theo, IV, and Greeks."""
    print(f"\nFetching option chain for {expiration_str}...")
    chain = ticker.option_chain(expiration_str)

    today = dt.date.today()
    expiration = dt.datetime.strptime(expiration_str, "%Y-%m-%d").date()
    days_to_exp = (expiration - today).days
    T = days_to_exp / 365.25

    if T <= 0:
        print("Error: expiration is in the past or today.")
        sys.exit(1)

    print(f"  Days to expiration: {days_to_exp}")

    rows = []
    for option_type, df in [("call", chain.calls), ("put", chain.puts)]:
        # Keep strikes within ±STRIKE_RANGE of spot, and only liquid quotes
        df = df[(df["strike"] >= spot * (1 - STRIKE_RANGE)) &
                (df["strike"] <= spot * (1 + STRIKE_RANGE))]
        df = df[(df["bid"] > 0) & (df["ask"] > 0)].copy()
        df["mid"] = (df["bid"] + df["ask"]) / 2

        for _, row in df.iterrows():
            K = float(row["strike"])
            market = float(row["mid"])

            bs_theo = bs_price(spot, K, T, RISK_FREE_RATE, hist_vol, option_type)
            iv = implied_volatility(market, spot, K, T, RISK_FREE_RATE, option_type)
            # Use IV for greeks if we got one, else fall back to historical
            sigma_for_greeks = iv if not np.isnan(iv) else hist_vol
            g = bs_greeks(spot, K, T, RISK_FREE_RATE, sigma_for_greeks, option_type)

            rows.append({
                "type": option_type,
                "strike": K,
                "market": market,
                "bs_theo": bs_theo,
                "iv": iv,
                **g,
            })

    return pd.DataFrame(rows), T


# ----------------------------- OUTPUT ----------------------------- #

def print_table(df, spot, hist_vol):
    print("\n" + "=" * 78)
    print(f"  OPTION CHAIN ANALYSIS    Spot ${spot:,.2f}   Hist Vol {hist_vol*100:.1f}%")
    print("=" * 78)
    print(f"  {'Type':<5}{'Strike':>9}{'Market':>9}{'BS Theo':>9}{'IV':>8}"
          f"{'Delta':>9}{'Gamma':>10}{'Theta':>9}{'Vega':>8}")
    print("  " + "-" * 74)

    df_sorted = df.sort_values(["type", "strike"])
    last_type = None
    for _, row in df_sorted.iterrows():
        if last_type and row["type"] != last_type:
            print("  " + "-" * 74)
        last_type = row["type"]
        iv_str = f"{row['iv']*100:.1f}%" if not np.isnan(row["iv"]) else "—"
        print(f"  {row['type']:<5}{row['strike']:>9.2f}{row['market']:>9.2f}"
              f"{row['bs_theo']:>9.2f}{iv_str:>8}{row['delta']:>9.3f}"
              f"{row['gamma']:>10.5f}{row['theta']:>9.3f}{row['vega']:>8.3f}")


def print_insights(df, spot, hist_vol):
    calls = df[df["type"] == "call"]
    puts = df[df["type"] == "put"]

    # IVs near the money only — wings are noisy
    near_atm_calls = calls[(calls["strike"] >= spot * 0.95) & (calls["strike"] <= spot * 1.05)]
    near_atm_puts = puts[(puts["strike"] >= spot * 0.95) & (puts["strike"] <= spot * 1.05)]
    avg_iv_calls = near_atm_calls["iv"].mean()
    avg_iv_puts = near_atm_puts["iv"].mean()
    avg_iv_atm = np.nanmean([avg_iv_calls, avg_iv_puts])

    print("\n" + "=" * 60)
    print("  INSIGHTS")
    print("=" * 60)
    print(f"  Near-ATM avg IV (calls):   {avg_iv_calls*100:.2f}%")
    print(f"  Near-ATM avg IV (puts):    {avg_iv_puts*100:.2f}%")
    print(f"  Historical vol:            {hist_vol*100:.2f}%")

    if not np.isnan(avg_iv_atm):
        vrp = avg_iv_atm - hist_vol
        if vrp > 0.02:
            print(f"\n  → Volatility Risk Premium: IV exceeds historical vol by "
                  f"{vrp*100:.1f}pp.")
            print(f"    Options sellers are typically paid this premium — buyers")
            print(f"    overpay for protection / speculation. Persistent pattern.")
        elif vrp < -0.02:
            print(f"\n  → Unusual: IV is BELOW historical vol by {abs(vrp)*100:.1f}pp.")
            print(f"    Market expects calmer days ahead than recent history.")

    if not np.isnan(avg_iv_puts - avg_iv_calls):
        skew = avg_iv_puts - avg_iv_calls
        if skew > 0.02:
            print(f"\n  → Put skew: puts more expensive than calls by "
                  f"{skew*100:.1f}pp.")
            print(f"    Typical equity-market behavior — investors pay up for")
            print(f"    crash protection.")
        elif skew < -0.02:
            print(f"\n  → Reverse skew: calls more expensive than puts by "
                  f"{abs(skew)*100:.1f}pp.")
            print(f"    Speculative bullish positioning — common in meme/crypto plays.")


def plot_analysis(df, spot, hist_vol, expiration_str, T):
    calls = df[df["type"] == "call"].sort_values("strike")
    puts = df[df["type"] == "put"].sort_values("strike")

    fig, axes = plt.subplots(3, 1, figsize=(12, 13))

    # 1) Volatility smile
    ax = axes[0]
    ax.plot(calls["strike"], calls["iv"] * 100, "o-", color="seagreen",
            label="Calls IV", markersize=5)
    ax.plot(puts["strike"], puts["iv"] * 100, "o-", color="crimson",
            label="Puts IV", markersize=5)
    ax.axhline(hist_vol * 100, color="black", linestyle="--", alpha=0.6,
               label=f"Historical Vol ({hist_vol*100:.1f}%)")
    ax.axvline(spot, color="steelblue", linestyle=":", alpha=0.6,
               label=f"Spot (${spot:,.2f})")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied Volatility (%)")
    ax.set_title(f"Volatility Smile — Expiration {expiration_str} "
                 f"({int(T*365.25)} days)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2) BS theoretical vs market
    ax = axes[1]
    ax.scatter(calls["bs_theo"], calls["market"], color="seagreen",
               label="Calls", alpha=0.7, s=40)
    ax.scatter(puts["bs_theo"], puts["market"], color="crimson",
               label="Puts", alpha=0.7, s=40)
    lim = max(df["market"].max(), df["bs_theo"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", alpha=0.5, label="Fair line (BS = Market)")
    ax.set_xlabel("BS Theoretical Price (using historical vol)")
    ax.set_ylabel("Market Mid Price")
    ax.set_title("BS Theoretical vs Market Price\n"
                 "(points above the line = market pays MORE than BS predicts)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3) Delta and Gamma vs strike
    ax = axes[2]
    ax.plot(calls["strike"], calls["delta"], "o-", color="seagreen",
            label="Call Delta", markersize=4)
    ax.plot(puts["strike"], puts["delta"], "o-", color="crimson",
            label="Put Delta", markersize=4)
    ax.axvline(spot, color="steelblue", linestyle=":", alpha=0.5)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Delta")
    ax.set_title("Delta and Gamma vs Strike")
    ax.legend(loc="center left")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(calls["strike"], calls["gamma"], "^--", color="darkgreen",
             alpha=0.6, label="Call Gamma", markersize=4)
    ax2.set_ylabel("Gamma")
    ax2.legend(loc="center right")

    plt.tight_layout()
    plt.savefig("options_analysis.png", dpi=120)
    plt.close()
    print("\n  Saved: options_analysis.png")


# ----------------------------- MAIN ----------------------------- #

def main():
    ticker_str = get_user_input()
    ticker, spot, hist_vol, expirations = fetch_stock_data(ticker_str)
    expiration_str = pick_expiration(expirations)

    df, T = analyze_chain(ticker, spot, hist_vol, expiration_str)
    if df.empty:
        print("\nNo liquid options found near the money. Try a different expiration.")
        return

    print_table(df, spot, hist_vol)
    print_insights(df, spot, hist_vol)
    plot_analysis(df, spot, hist_vol, expiration_str, T)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()