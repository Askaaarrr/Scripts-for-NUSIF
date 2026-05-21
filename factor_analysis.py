"""
Factor Analysis — Fama-French factor decomposition for a single stock.

What it does:
  Regresses a stock's daily excess returns on Fama-French factors to
  decompose its returns into exposures to known systematic risks:

    Mkt-RF — market excess return  (broad market beta)
    SMB    — Small Minus Big       (size factor)
    HML    — High Minus Low B/M    (value factor)
    RMW    — Robust Minus Weak     (profitability factor, FF5)
    CMA    — Conservative Minus Aggressive (investment factor, FF5)
    MOM    — Momentum              (Carhart extension)
    Alpha  — unexplained excess return (the residual after factors)

Output:
  - FF 3-factor regression (classic)
  - FF 5-factor + Momentum regression (modern)
  - Plain-English interpretation of each loading
  - Rolling factor exposures chart

Data source: Ken French Data Library (free, academic) via pandas-datareader.

Usage:  python3 factor_analysis.py
"""

import sys
import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import statsmodels.api as sm
from pandas_datareader.famafrench import FamaFrenchReader


# ----------------------------- USER INPUT ----------------------------- #

def get_user_input():
    print("=" * 60)
    print("  FACTOR ANALYSIS — Fama-French Decomposition")
    print("=" * 60)
    print("\nEnter a single ticker symbol (US stock works best).")
    print("Example: NVDA, BRK-B, KO, AAPL")
    ticker = input("> ").strip().upper()
    if not ticker:
        print("Error: ticker required.")
        sys.exit(1)

    print("\nNumber of years of history (Enter = 5):")
    raw = input("> ").strip()
    try:
        years = int(raw) if raw else 5
        if years < 1 or years > 30:
            print(f"  Out of range, using default 5.")
            years = 5
    except ValueError:
        years = 5

    return ticker, years


# ----------------------------- DATA ----------------------------- #

def download_stock(ticker, start, end):
    print(f"\nDownloading {ticker} from {start} to {end}...")
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    prices = data["Close"].dropna()
    if prices.empty:
        print(f"Error: no data for {ticker}.")
        sys.exit(1)

    # Daily simple returns in percent (matches Ken French convention)
    returns = (prices / prices.shift(1) - 1).dropna() * 100
    print(f"  Loaded {len(returns)} trading days.")
    return returns


def fetch_ff_factors(start, end):
    """Fetch FF 5-factor + Momentum daily from Ken French library."""
    print("\nFetching Fama-French factors from Ken French library (Dartmouth)...")

    try:
        ff5 = FamaFrenchReader(
            "F-F_Research_Data_5_Factors_2x3_daily",
            start=start, end=end,
        ).read()[0]
        mom = FamaFrenchReader(
            "F-F_Momentum_Factor_daily",
            start=start, end=end,
        ).read()[0]
    except Exception as e:
        print(f"Error fetching Fama-French data: {e}")
        print("\nPossible causes:")
        print("  - No internet connection")
        print("  - Ken French website temporarily down")
        print("  - pandas-datareader version issue (try: pip install -U pandas-datareader)")
        sys.exit(1)

    # Strip whitespace from column names (sometimes "Mom " with trailing space)
    ff5.columns = [c.strip() for c in ff5.columns]
    mom.columns = [c.strip() for c in mom.columns]

    factors = ff5.join(mom, how="inner")
    # Rename momentum column to "MOM" for consistency
    if "Mom" in factors.columns:
        factors = factors.rename(columns={"Mom": "MOM"})

    print(f"  Loaded {len(factors)} days of factor data.")
    return factors


# ----------------------------- REGRESSION ----------------------------- #

def run_regression(stock_returns, factors, factor_list):
    """Run OLS: (R_stock - RF) = α + Σ β_i × factor_i + ε."""
    df = pd.concat([stock_returns.rename("stock"), factors], axis=1).dropna()
    y = df["stock"] - df["RF"]
    X = sm.add_constant(df[factor_list])
    model = sm.OLS(y, X).fit()
    return model, df


def print_regression_results(model, factor_list, title):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")
    print(f"  {'Factor':<10}{'Coefficient':>20}{'t-stat':>10}{'p-value':>10}{'Sig':>5}")
    print("  " + "-" * 55)

    for name in ["const"] + factor_list:
        label = "Alpha" if name == "const" else name
        coef = model.params[name]
        t = model.tvalues[name]
        p = model.pvalues[name]
        sig = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))

        if name == "const":
            # Alpha is daily — annualize to %/year for readability
            ann = coef * 252
            coef_str = f"{coef:.4f}  ({ann:+.2f}%/yr)"
        else:
            coef_str = f"{coef:.4f}"
        print(f"  {label:<10}{coef_str:>20}{t:>10.2f}{p:>10.4f}{sig:>5}")

    print(f"\n  R²:        {model.rsquared:.4f}")
    print(f"  Adj R²:    {model.rsquared_adj:.4f}")
    print(f"  N obs:     {int(model.nobs)}")
    print(f"  Signif:    *** p<0.01, ** p<0.05, * p<0.10")


def interpret(model, factor_list):
    """Plain-English interpretation of each significant loading."""
    print(f"\n  Plain-English Interpretation:")
    p = model.params
    pv = model.pvalues

    # Alpha
    alpha_ann = p["const"] * 252
    if pv["const"] < 0.10:
        verdict = "POSITIVE skill / unexplained edge" if alpha_ann > 0 else "NEGATIVE skill / underperformance"
        print(f"    • Alpha {alpha_ann:+.2f}%/yr is statistically significant — {verdict}.")
    else:
        print(f"    • Alpha {alpha_ann:+.2f}%/yr is NOT significant — once you account")
        print(f"      for factor exposures, this stock has no measurable edge.")

    # Market beta
    if "Mkt-RF" in factor_list:
        b = p["Mkt-RF"]
        if b > 1.2:    note = "aggressive — moves more than market"
        elif b > 0.8:  note = "market-like exposure"
        elif b > 0.4:  note = "defensive — moves less than market"
        else:          note = "low market sensitivity"
        print(f"    • Market beta = {b:.2f}  →  {note}")

    # SMB
    if "SMB" in factor_list:
        s = p["SMB"]
        if s > 0.3:     print(f"    • SMB = {s:+.2f}  →  behaves like a SMALL-CAP")
        elif s < -0.3:  print(f"    • SMB = {s:+.2f}  →  behaves like a LARGE-CAP")
        else:           print(f"    • SMB = {s:+.2f}  →  no clear size tilt")

    # HML
    if "HML" in factor_list:
        h = p["HML"]
        if h > 0.3:     print(f"    • HML = {h:+.2f}  →  behaves like a VALUE stock (cheap on book/market)")
        elif h < -0.3:  print(f"    • HML = {h:+.2f}  →  behaves like a GROWTH stock (expensive on book/market)")
        else:           print(f"    • HML = {h:+.2f}  →  no clear value/growth tilt")

    # RMW
    if "RMW" in factor_list:
        r = p["RMW"]
        if r > 0.2:     print(f"    • RMW = {r:+.2f}  →  tilts toward HIGH-profitability firms")
        elif r < -0.2:  print(f"    • RMW = {r:+.2f}  →  tilts toward LOW-profitability firms")

    # CMA
    if "CMA" in factor_list:
        c = p["CMA"]
        if c > 0.2:     print(f"    • CMA = {c:+.2f}  →  tilts toward CONSERVATIVE (low capex) firms")
        elif c < -0.2:  print(f"    • CMA = {c:+.2f}  →  tilts toward AGGRESSIVE (high capex) firms")

    # Momentum
    if "MOM" in factor_list:
        m = p["MOM"]
        if m > 0.2:     print(f"    • MOM = {m:+.2f}  →  behaves like a momentum WINNER")
        elif m < -0.2:  print(f"    • MOM = {m:+.2f}  →  behaves like a momentum LOSER (contrarian)")

    print(f"\n    • Factors explain {model.rsquared*100:.1f}% of return variation.")
    print(f"      Remaining {(1 - model.rsquared)*100:.1f}% is idiosyncratic (company-specific) noise.")


# ----------------------------- ROLLING BETAS ----------------------------- #

def plot_rolling_betas(stock_returns, factors, ticker, window=126):
    """Rolling OLS regression to show how factor exposures evolve over time."""
    print(f"\nComputing rolling factor betas (window = {window} days)...")
    df = pd.concat([stock_returns.rename("stock"), factors], axis=1).dropna()
    cols = ["Mkt-RF", "SMB", "HML"]

    rolling = {c: [] for c in cols}
    dates = []
    for i in range(window, len(df) + 1):
        win = df.iloc[i - window:i]
        y = win["stock"] - win["RF"]
        X = sm.add_constant(win[cols])
        try:
            res = sm.OLS(y, X).fit()
            for c in cols:
                rolling[c].append(res.params[c])
            dates.append(win.index[-1])
        except Exception:
            continue

    fig, ax = plt.subplots(figsize=(12, 6))
    palette = {"Mkt-RF": "steelblue", "SMB": "orange", "HML": "seagreen"}
    for c in cols:
        ax.plot(dates, rolling[c], label=c, color=palette[c], linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.axhline(1, color="black", linewidth=0.5, linestyle="--", alpha=0.3)
    ax.set_xlabel("Date")
    ax.set_ylabel("Factor Loading (β)")
    ax.set_title(f"{ticker} — Rolling Factor Exposures (window = {window} trading days)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("factor_rolling.png", dpi=120)
    plt.close()
    print("  Saved: factor_rolling.png")


# ----------------------------- MAIN ----------------------------- #

def main():
    ticker, years = get_user_input()

    end = dt.date.today()
    start = end - dt.timedelta(days=int(years * 365.25))

    stock_returns = download_stock(ticker, start, end)
    factors = fetch_ff_factors(start, end)

    # 3-factor model
    ff3 = ["Mkt-RF", "SMB", "HML"]
    m3, _ = run_regression(stock_returns, factors, ff3)
    print_regression_results(m3, ff3, f"FAMA-FRENCH 3-FACTOR — {ticker}")
    interpret(m3, ff3)

    # 5-factor + momentum (only if columns are present — Ken French sometimes
    # has slight name variations across regions)
    ff5_extras = [c for c in ["RMW", "CMA", "MOM"] if c in factors.columns]
    ff5 = ff3 + ff5_extras
    if len(ff5) > 3:
        m5, _ = run_regression(stock_returns, factors, ff5)
        print_regression_results(m5, ff5, f"FAMA-FRENCH 5-FACTOR + MOMENTUM — {ticker}")
        interpret(m5, ff5)

    # Rolling betas chart
    plot_rolling_betas(stock_returns, factors, ticker)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()