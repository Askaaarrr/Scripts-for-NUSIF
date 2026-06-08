"""
Stock Screener — identify fast-growing stocks based on financial metrics and momentum.

Features:
  1. Fetches growth metrics (Revenue Growth, Earnings Growth) from Yahoo Finance.
  2. Calculates price momentum (6-month return).
  3. Computes a composite Growth Score to rank stocks.
  4. Displays a ranked table of potential high-growth opportunities.

Usage: python3 stock_screener.py
"""

import sys
import pandas as pd
import yfinance as yf
import numpy as np

# ----------------------------- CONFIG ----------------------------- #

DEFAULT_TICKERS = [
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA",
    "AMD", "NFLX", "TSM", "ASML", "AVGO", "ORCL", "CRM", "NOW"
]

# ----------------------------- USER INPUT ----------------------------- #

def get_user_input():
    print("=" * 60)
    print("  STOCK GROWTH SCREENER")
    print("=" * 60)
    print("\nEnter stock tickers separated by commas (or press Enter for default list).")
    print(f"Default: {', '.join(DEFAULT_TICKERS[:10])}...")
    raw = input("> ").strip()

    if raw:
        tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    else:
        tickers = DEFAULT_TICKERS

    if not tickers:
        print("Error: no tickers provided.")
        sys.exit(1)

    return tickers

# ----------------------------- DATA FETCHING ----------------------------- #

def fetch_growth_data(tickers):
    print(f"\n[1/3] Fetching data for {len(tickers)} tickers...")
    results = []

    for t in tickers:
        try:
            print(f"  Processing {t}...", end="\r")
            ticker_obj = yf.Ticker(t)
            info = ticker_obj.info

            # Growth metrics
            rev_growth = info.get("revenueGrowth")
            earn_growth = info.get("earningsGrowth")
            roe = info.get("returnOnEquity")
            fwd_pe = info.get("forwardPE")

            # Momentum (Approx 6 months)
            hist = ticker_obj.history(period="6mo")
            if len(hist) > 0:
                momentum = (hist["Close"].iloc[-1] / hist["Close"].iloc[0]) - 1
            else:
                momentum = None

            results.append({
                "Ticker": t,
                "Rev Growth": rev_growth,
                "Earn Growth": earn_growth,
                "ROE": roe,
                "Fwd P/E": fwd_pe,
                "6M Momentum": momentum
            })
        except Exception as e:
            print(f"  Error fetching {t}: {e}")

    print("\n  Data fetching complete.")
    return pd.DataFrame(results)

# ----------------------------- SCORING ----------------------------- #

def calculate_scores(df):
    print("\n[2/3] Calculating Growth Scores...")

    # Fill NAs for scoring
    score_df = df.copy()
    for col in ["Rev Growth", "Earn Growth", "ROE", "6M Momentum"]:
        score_df[col] = score_df[col].fillna(score_df[col].median())

    # Ranking components (higher is better)
    # Use percentiles to normalize different scales
    score_df["rev_rank"] = score_df["Rev Growth"].rank(pct=True)
    score_df["earn_rank"] = score_df["Earn Growth"].rank(pct=True)
    score_df["roe_rank"] = score_df["ROE"].rank(pct=True)
    score_df["mom_rank"] = score_df["6M Momentum"].rank(pct=True)

    # Composite Score (Weighted average)
    # 30% Rev Growth, 30% Earn Growth, 20% ROE, 20% Momentum
    score_df["Growth Score"] = (
        score_df["rev_rank"] * 0.30 +
        score_df["earn_rank"] * 0.30 +
        score_df["roe_rank"] * 0.20 +
        score_df["mom_rank"] * 0.20
    ) * 100

    return score_df.sort_values(by="Growth Score", ascending=False)

# ----------------------------- DISPLAY ----------------------------- #

def display_results(df):
    print("\n[3/3] TOP GROWTH PROSPECTS")
    print("-" * 100)

    # Formatting for display
    display_df = df.copy()

    cols_to_format = {
        "Rev Growth": "{:.1%}",
        "Earn Growth": "{:.1%}",
        "ROE": "{:.1%}",
        "6M Momentum": "{:.1%}",
        "Growth Score": "{:.1f}",
        "Fwd P/E": "{:.1f}"
    }

    # Convert to string with formatting
    for col, fmt in cols_to_format.items():
        display_df[col] = display_df[col].apply(lambda x: fmt.format(x) if pd.notnull(x) else "N/A")

    final_cols = ["Ticker", "Growth Score", "Rev Growth", "Earn Growth", "6M Momentum", "Fwd P/E"]
    print(display_df[final_cols].to_string(index=False))

    print("-" * 100)
    print("Growth Score is a composite percentile rank (0-100) based on")
    print("Revenue Growth, Earnings Growth, ROE, and 6-Month Momentum.")

# ----------------------------- MAIN ----------------------------- #

def main():
    tickers = get_user_input()
    raw_data = fetch_growth_data(tickers)

    if raw_data.empty:
        print("No data retrieved. Exiting.")
        return

    scored_data = calculate_scores(raw_data)
    display_results(scored_data)

if __name__ == "__main__":
    main()
