"""
ETF Risk Analyzer — automated Exchange-Traded Fund risk analysis tool.

Features:
  1. Downloads historical data for user-selected ETFs and S&P 500 (^GSPC).
  2. Fetches ETF-specific metadata (Expense Ratio, Assets Under Management, Category, Yield).
  3. Computes historical risk metrics: Annual Volatility, Beta, Sharpe Ratio, Sortino Ratio, Max Drawdown, and Tracking Error.
  4. Calculates tail risk metrics: 95% and 99% Value at Risk (VaR) and Conditional VaR (CVaR).
  5. Implements an automated 5-tier Risk Grading Engine (1=Low, 5=High/Leveraged).
  6. Generates qualitative risk diagnostics (Volatility, Market, Cost, Liquidity, and Tail Risk).
  7. Visualizes performance and drawdowns, saving plots to 'etf_performance_comparison.png' and 'etf_drawdown_profile.png'.

Usage: python3 etf_analyzer.py
"""

import sys
import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# ----------------------------- CONFIG ----------------------------- #

BENCHMARK = "^GSPC"  # S&P 500
RISK_FREE_RATE = 0.04  # Annual Risk-Free Rate (~4% US Treasury)
TRADING_DAYS = 252

# ----------------------------- USER INTERFACE ----------------------------- #

def get_user_input():
    print("=" * 75)
    print("  AUTOMATED ETF RISK ANALYZER")
    print("=" * 75)
    print("Enter ETF tickers separated by commas.")
    print("Example: SPY, QQQ, XLK, ARKK, BIL")
    raw = input("> ").strip()
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]

    if not tickers:
        print("Error: at least one ETF ticker is required.")
        sys.exit(1)

    print("\nSelect period to analyze (Enter = 3y):")
    print("Options: 1y, 2y, 3y, 5y, 10y, max")
    period = input("> ").strip() or "3y"

    return tickers, period

# ----------------------------- DATA DOWNLOAD ----------------------------- #

def download_etf_data(tickers, period):
    print(f"\n[1/4] Downloading price data and metadata for {period}...")
    symbols = list(set(tickers + [BENCHMARK]))
    
    # Download prices
    prices = yf.download(symbols, period=period, progress=False, auto_adjust=True)
    if isinstance(prices.columns, pd.MultiIndex):
        close_prices = prices["Close"]
    else:
        close_prices = prices[["Close"]].rename(columns={"Close": symbols[0]})
        
    close_prices = close_prices.dropna()
    
    if close_prices.empty:
        print("Error: failed to download pricing data.")
        sys.exit(1)

    # Filter out missing tickers
    available = [t for t in tickers if t in close_prices.columns]
    if not available:
        print("Error: none of the requested ETFs have available pricing data.")
        sys.exit(1)

    if BENCHMARK not in close_prices.columns:
        print(f"Warning: benchmark {BENCHMARK} is missing. Re-fetching benchmark...")
        bench_data = yf.download(BENCHMARK, period=period, progress=False, auto_adjust=True)
        if not bench_data.empty:
            close_prices[BENCHMARK] = bench_data["Close"] if "Close" in bench_data else bench_data

    # Fetch metadata for each ETF
    metadata = {}
    for t in available:
        try:
            print(f"  Fetching metadata for {t}...", end="\r")
            ticker_obj = yf.Ticker(t)
            info = ticker_obj.info
            
            name = info.get("longName") or info.get("shortName") or f"{t} ETF"
            family = info.get("fundFamily") or "N/A"
            category = info.get("category") or "N/A"
            
            # Expense ratio check
            expense = info.get("netExpenseRatio")
            if expense is None:
                expense = info.get("expenseRatio")
            if expense is not None:
                expense = expense / 100
                
            # Assets under management
            assets = info.get("totalAssets")
            if assets is None:
                assets = info.get("netAssets")
                
            # Dividend yield
            div_yield = info.get("yield")
            if div_yield is None:
                div_yield = info.get("dividendYield")
            if div_yield is None:
                div_yield = info.get("trailingAnnualDividendYield")

            metadata[t] = {
                "name": name,
                "family": family,
                "category": category,
                "expense": expense,
                "assets": assets,
                "yield": div_yield
            }
        except Exception as e:
            # Fallback metadata in case of connection or API limits
            metadata[t] = {
                "name": f"{t} ETF",
                "family": "N/A",
                "category": "Equity",
                "expense": None,
                "assets": None,
                "yield": None
            }

    print("\n  Data loading complete.")
    return close_prices, available, metadata

# ----------------------------- METRIC CALCULATIONS ----------------------------- #

def calculate_risk_metrics(prices, tickers, metadata):
    print("\n[2/4] Calculating risk & volatility metrics...")
    
    # Calculate daily returns
    returns = (prices / prices.shift(1) - 1).dropna()
    benchmark_returns = returns[BENCHMARK] if BENCHMARK in returns.columns else None
    
    results = {}
    
    for t in tickers:
        try:
            etf_ret = returns[t]
            
            # Annualized Return & Volatility
            ann_ret = etf_ret.mean() * TRADING_DAYS
            ann_vol = etf_ret.std() * np.sqrt(TRADING_DAYS)
            
            # Sharpe Ratio
            sharpe = (ann_ret - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0
            
            # Downside Deviation & Sortino Ratio
            # Semi-deviation where returns are below zero
            downside_diff = etf_ret.copy()
            downside_diff[downside_diff > 0] = 0
            downside_std = np.sqrt(np.mean(downside_diff**2)) * np.sqrt(TRADING_DAYS)
            sortino = (ann_ret - RISK_FREE_RATE) / downside_std if downside_std > 0 else 0
            
            # Maximum Drawdown
            wealth = (1 + etf_ret).cumprod()
            peak = wealth.cummax()
            drawdowns = (wealth - peak) / peak
            max_dd = drawdowns.min()
            
            # Drawdown recovery period
            trough_idx = drawdowns.idxmin()
            peak_idx = wealth.loc[:trough_idx].idxmax()
            peak_val = wealth.loc[peak_idx]
            after_trough = wealth.loc[trough_idx:]
            recovery = after_trough[after_trough >= peak_val]
            
            if not recovery.empty:
                recovery_days = (recovery.index[0] - trough_idx).days
            else:
                recovery_days = -1 # Unrecovered
                
            # Value at Risk (Historical)
            var_95 = np.percentile(etf_ret, 5)
            var_99 = np.percentile(etf_ret, 1)
            
            # Conditional Value at Risk
            cvar_95 = etf_ret[etf_ret <= var_95].mean()
            cvar_99 = etf_ret[etf_ret <= var_99].mean()
            
            # Beta & Tracking Error relative to Benchmark
            beta = 1.0
            tracking_error = 0.0
            if benchmark_returns is not None:
                cov = etf_ret.cov(benchmark_returns)
                m_var = benchmark_returns.var()
                beta = cov / m_var if m_var > 0 else 1.0
                
                # Active return tracking error
                active_ret = etf_ret - benchmark_returns
                tracking_error = active_ret.std() * np.sqrt(TRADING_DAYS)
                
            results[t] = {
                "Ticker": t,
                "Name": metadata[t]["name"],
                "Category": metadata[t]["category"],
                "Expense Ratio": metadata[t]["expense"],
                "AUM": metadata[t]["assets"],
                "Yield": metadata[t]["yield"],
                "Ann Return": ann_ret,
                "Ann Volatility": ann_vol,
                "Beta": beta,
                "Sharpe": sharpe,
                "Sortino": sortino,
                "Max DD": max_dd,
                "Recovery Days": recovery_days,
                "VaR 95%": var_95,
                "VaR 99%": var_99,
                "CVaR 95%": cvar_95,
                "CVaR 99%": cvar_99,
                "Tracking Error": tracking_error
            }
        except Exception as e:
            print(f"  Error calculating metrics for {t}: {e}")
            
    return results, returns

# ----------------------------- RISK GRADING ENGINE ----------------------------- #

def evaluate_risk_rating(metrics):
    # Determine risk grade (1-5 scale) and diagnosis
    vol = metrics["Ann Volatility"]
    beta = abs(metrics["Beta"])
    max_dd = abs(metrics["Max DD"])
    expense = metrics["Expense Ratio"]
    aum = metrics["AUM"]
    
    # 1. Volatility Risk
    if vol < 0.08:
        vol_desc = "Low Volatility (Conservative)"
        vol_score = 1
    elif vol < 0.15:
        vol_desc = "Moderate Volatility (Stable)"
        vol_score = 2
    elif vol < 0.22:
        vol_desc = "Above-Average Volatility (Growth-oriented)"
        vol_score = 3
    elif vol < 0.35:
        vol_desc = "High Volatility (Aggressive Sector)"
        vol_score = 4
    else:
        vol_desc = "Extreme Volatility (Speculative/Leveraged)"
        vol_score = 5

    # 2. Beta (Market Sensitivity)
    if beta < 0.3:
        beta_desc = "Very Low Market Sensitivity (Uncorrelated / Defensive)"
        beta_score = 1
    elif beta < 0.8:
        beta_desc = "Low Market Sensitivity (Defensive)"
        beta_score = 2
    elif beta < 1.25:
        beta_desc = "Market-Matching Sensitivity (Standard Equity)"
        beta_score = 3
    elif beta < 1.75:
        beta_desc = "High Market Sensitivity (Growth/Tech Core)"
        beta_score = 4
    else:
        beta_desc = "Ultra-High Market Sensitivity (Leveraged/Speculative)"
        beta_score = 5
        
    # 3. Drawdown Risk
    if max_dd < 0.08:
        dd_score = 1
    elif max_dd < 0.18:
        dd_score = 2
    elif max_dd < 0.30:
        dd_score = 3
    elif max_dd < 0.45:
        dd_score = 4
    else:
        dd_score = 5
        
    # Calculate weighted points for overall Risk Grade (1-5)
    # 40% Volatility, 30% Beta, 30% Drawdown
    raw_grade = vol_score * 0.40 + beta_score * 0.30 + dd_score * 0.30
    overall_grade = int(round(raw_grade))
    overall_grade = max(1, min(5, overall_grade)) # Clamp between 1 and 5
    
    grades_map = {
        1: "1 - Low Risk",
        2: "2 - Low-Medium Risk",
        3: "3 - Medium Risk",
        4: "4 - Medium-High Risk",
        5: "5 - High / Speculative Risk"
    }
    
    critique = []
    
    # Cost Risk
    if expense is not None:
        if expense > 0.006:
            critique.append(f"• [HIGH COST]: Expense ratio is high ({expense:.2%}). Over time, high fees will significantly drag down performance.")
        elif expense < 0.0015:
            critique.append(f"• [COST EFFICIENCY]: Very low expense ratio ({expense:.2%}), preserving maximum returns for investors.")
            
    # Size/Liquidity Risk
    if aum is not None:
        if aum < 100_000_000:
            critique.append(f"• [LIQUIDITY/CLOSURE RISK]: Assets Under Management (AUM) is under $100M (${aum/1e6:.1f}M). Watch out for wide bid-ask spreads and potential fund closure.")
        elif aum > 10_000_000_000:
            critique.append(f"• [EXCELLENT LIQUIDITY]: Deeply capitalized fund (AUM over $10B), ensuring tight spreads and high trading volume.")

    # Volatility warning
    if vol_score >= 4:
        critique.append(f"• [HIGH VOLATILITY]: High annualized volatility ({vol:.1%}). Significant capital fluctuations should be expected.")
        
    # Drawdown warning
    if max_dd >= 0.30:
        recovery_str = f"recovering in {metrics['Recovery Days']} days" if metrics["Recovery Days"] != -1 else "has not yet recovered to its peak"
        critique.append(f"• [SEVERE HISTORICAL DRAWDOWN]: Peak-to-trough drawdown reached -{max_dd:.1%} ({recovery_str}). Ensure your risk tolerance supports this.")
        
    # Tail Risk (CVaR)
    cvar_val = abs(metrics["CVaR 95%"])
    critique.append(f"• [TAIL RISK]: In the worst 5% of trading days, this ETF loses an average of {cvar_val:.2%} of its value in a single day.")

    if not critique:
        critique.append("• Overall risk profile is standard for this asset class. No anomalies detected.")
        
    return grades_map[overall_grade], critique

# ----------------------------- REPORT GENERATION ----------------------------- #

def generate_report(results, returns):
    print("\n[3/4] Generating Automated Risk Diagnosis Reports...")
    print("=" * 85)
    
    # Store grade assessments
    all_grades = {}
    
    for t, m in results.items():
        grade, critique = evaluate_risk_rating(m)
        all_grades[t] = grade
        
        print(f"ETF: {m['Name']} ({t})")
        print(f"Category: {m['Category']} | Fund Family: {m.get('family', 'N/A')}")
        print(f"Risk Rating Grade: {grade}")
        print("-" * 85)
        print("  Key Risk Metrics:")
        print(f"    - Annualized Volatility:  {m['Ann Volatility']*100:6.2f}%  (Benchmark: {returns[BENCHMARK].std()*np.sqrt(TRADING_DAYS)*100:.2f}%)")
        print(f"    - Market Beta vs S&P 500: {m['Beta']:8.3f}")
        print(f"    - Sharpe Ratio (Rf=4%):   {m['Sharpe']:8.3f}")
        print(f"    - Sortino Ratio:          {m['Sortino']:8.3f}")
        print(f"    - Maximum Drawdown:      {m['Max DD']*100:7.2f}%")
        print(f"    - Tracking Error vs SPY:  {m['Tracking Error']*100:6.2f}%")
        print(f"    - 95% Value at Risk (1D): {abs(m['VaR 95%'])*100:6.2f}% (Expected maximum daily loss)")
        
        print("\n  Risk Diagnosis & Critique:")
        for line in critique:
            print(f"    {line}")
        print("=" * 85)
        
    # Summary Table
    print("\n  SUMMARY RISK MATRIX")
    print("-" * 90)
    print(f"{'Ticker':<8}{'Risk Rating':<24}{'Vol (Ann)':>10}{'Beta':>8}{'Max DD':>10}{'Sharpe':>8}{'Expense':>9}")
    print("-" * 90)
    for t, m in results.items():
        exp_str = f"{m['Expense Ratio']*100:.2f}%" if m['Expense Ratio'] is not None else "N/A"
        print(f"{t:<8}{all_grades[t]:<24}{m['Ann Volatility']*100:9.1f}%{m['Beta']:8.2f}{m['Max DD']*100:9.1f}%{m['Sharpe']:8.2f}{exp_str:>9}")
    print("-" * 90)

    # Plot Visualizations
    plot_etf_performance(returns, list(results.keys()))

# ----------------------------- PLOTTING VISUALIZATION ----------------------------- #

def plot_etf_performance(returns, tickers):
    # Set dark-themed aesthetics
    plt.style.use('dark_background')
    
    # 1. Cumulative Performance Plot
    fig, ax = plt.subplots(figsize=(11, 6))
    
    # Cumulative returns
    cum_returns = (1 + returns).cumprod() - 1
    
    # Plot benchmark
    if BENCHMARK in cum_returns.columns:
        ax.plot(cum_returns.index, cum_returns[BENCHMARK] * 100, color="gray", linestyle="--", linewidth=1.5, alpha=0.7, label="S&P 500 Benchmark")
        
    # Plot tickers with vibrant colors
    colors = plt.cm.rainbow(np.linspace(0, 1, len(tickers)))
    for t, col in zip(tickers, colors):
        ax.plot(cum_returns.index, cum_returns[t] * 100, label=t, color=col, linewidth=2)
        
    ax.set_title("ETF Cumulative Performance Comparison", fontsize=14, pad=15, fontweight='bold', color='#00E5FF')
    ax.set_xlabel("Date", fontsize=11, color='#AAAAAA')
    ax.set_ylabel("Cumulative Return (%)", fontsize=11, color='#AAAAAA')
    ax.legend(loc="upper left", framealpha=0.2)
    ax.grid(True, linestyle=":", alpha=0.3)
    plt.tight_layout()
    
    perf_file = "etf_performance_comparison.png"
    plt.savefig(perf_file, dpi=150, facecolor='#121212')
    plt.close()
    print(f"\n  [✔] Performance plot saved as: {perf_file}")
    
    # 2. Drawdown Profile Plot
    fig, ax = plt.subplots(figsize=(11, 5))
    
    for t, col in zip(tickers, colors):
        wealth = (1 + returns[t]).cumprod()
        peak = wealth.cummax()
        dd = (wealth - peak) / peak
        ax.fill_between(dd.index, dd.values * 100, 0, color=col, alpha=0.15)
        ax.plot(dd.index, dd.values * 100, label=t, color=col, linewidth=1.2)
        
    ax.set_title("ETF Historical Drawdown Profile", fontsize=14, pad=15, fontweight='bold', color='#FF1744')
    ax.set_xlabel("Date", fontsize=11, color='#AAAAAA')
    ax.set_ylabel("Drawdown (%)", fontsize=11, color='#AAAAAA')
    ax.legend(loc="lower left", framealpha=0.2)
    ax.grid(True, linestyle=":", alpha=0.3)
    plt.tight_layout()
    
    dd_file = "etf_drawdown_profile.png"
    plt.savefig(dd_file, dpi=150, facecolor='#121212')
    plt.close()
    print(f"  [✔] Drawdown profile plot saved as: {dd_file}")
    print("=" * 85)

# ----------------------------- MAIN ----------------------------- #

def main():
    tickers, period = get_user_input()
    prices, available, metadata = download_etf_data(tickers, period)
    results, returns = calculate_risk_metrics(prices, available, metadata)
    
    if not results:
        print("No metrics calculated. Exiting.")
        return
        
    generate_report(results, returns)

if __name__ == "__main__":
    main()
