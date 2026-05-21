"""
ML Signals — anomaly detection and volatility analysis for a single ticker.

Features:
  1. Downloads historical OHLCV data from Yahoo Finance.
  2. Uses scikit-learn's Isolation Forest to flag statistical outliers
     in price/volume features (unusual trading days).
  3. Calculates historical volatility over multiple lookback windows.
  4. Saves an interactive Plotly HTML chart with anomalies highlighted
     in red.

Note: "anomalies" here means statistically unusual days, NOT insider
trading. Most flagged days correspond to public events (earnings,
news, macro shocks).

Usage:  python3 ml_signals.py
"""

import sys
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import IsolationForest
import plotly.graph_objects as go
from plotly.subplots import make_subplots


CONTAMINATION = 0.02      # fraction of days to flag as anomalies (~2%)
HISTORY_PERIOD = "5y"
TRADING_DAYS = 252


# ----------------------------- USER INPUT ----------------------------- #

def get_user_input():
    print("=" * 60)
    print("  ML SIGNALS — Anomaly Detection & Volatility Analysis")
    print("=" * 60)
    print("\nEnter a single ticker symbol.")
    print("Example: NVDA")
    ticker = input("> ").strip().upper()
    if not ticker:
        print("Error: ticker required.")
        sys.exit(1)

    print(f"\nPeriod of history (Enter = {HISTORY_PERIOD}):")
    print("Options: 1y, 2y, 5y, 10y, max")
    period = input("> ").strip() or HISTORY_PERIOD

    print(f"\nAnomaly rate in % (Enter = {CONTAMINATION*100:.0f}%):")
    print("Approximately what fraction of days to flag as unusual.")
    raw = input("> ").strip()
    contamination = CONTAMINATION
    if raw:
        try:
            c = float(raw) / 100
            if 0.001 <= c <= 0.2:
                contamination = c
            else:
                print(f"  Out of range, using default {CONTAMINATION*100:.0f}%.")
        except ValueError:
            print(f"  Not a number, using default {CONTAMINATION*100:.0f}%.")

    return ticker, period, contamination


# ----------------------------- DATA DOWNLOAD ----------------------------- #

def download_data(ticker, period):
    print(f"\nDownloading {period} of OHLCV data for {ticker}...")
    data = yf.download(ticker, period=period, progress=False, auto_adjust=True)

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.dropna()

    if data.empty or "Close" not in data.columns:
        print(f"Error: failed to download data for {ticker}.")
        sys.exit(1)

    if "Volume" not in data.columns or data["Volume"].sum() == 0:
        print("  Warning: no volume data — anomaly detection will use price only.")

    print(f"  Loaded {len(data)} trading days.")
    return data


# ----------------------------- VOLATILITY ----------------------------- #

def calculate_volatility(data):
    print("\n[1/3] Historical Volatility (annualized)")
    print("-" * 60)

    log_returns = np.log(data["Close"] / data["Close"].shift(1)).dropna()

    windows = [
        ("Last 7 days",   7),
        ("Last 21 days",  21),
        ("Last 63 days",  63),
        ("Last 252 days", 252),
        ("Full history",  len(log_returns)),
    ]

    print(f"  {'Window':<18}{'Annualized Vol':<18}Interpretation")
    print("  " + "-" * 56)
    for name, w in windows:
        if len(log_returns) >= w:
            vol = log_returns.tail(w).std() * np.sqrt(TRADING_DAYS)
            if vol < 0.15:
                note = "low"
            elif vol < 0.30:
                note = "moderate (typical large-cap stock)"
            elif vol < 0.50:
                note = "high (growth stock / small cap)"
            else:
                note = "very high (crypto, meme stock)"
            print(f"  {name:<18}{vol*100:>6.2f}%{'':<11}{note}")

    rolling_vol = log_returns.rolling(21).std() * np.sqrt(TRADING_DAYS)
    return rolling_vol


# ----------------------------- ANOMALY DETECTION ----------------------------- #

def prepare_features(data):
    """Build a feature matrix for Isolation Forest."""
    df = pd.DataFrame(index=data.index)
    df["log_return"] = np.log(data["Close"] / data["Close"].shift(1))
    df["abs_return"] = df["log_return"].abs()
    df["hl_range"] = (data["High"] - data["Low"]) / data["Close"]
    df["close_to_open"] = (data["Close"] - data["Open"]) / data["Open"]

    if "Volume" in data.columns and data["Volume"].sum() > 0:
        vol_ma = data["Volume"].rolling(20).mean()
        df["volume_ratio"] = data["Volume"] / vol_ma

    return df.dropna()


def detect_anomalies(features, contamination):
    print(f"\n[2/3] Anomaly Detection — Isolation Forest")
    print("-" * 60)
    print(f"  Training model (contamination={contamination*100:.1f}%, "
          f"{features.shape[1]} features, {len(features)} samples)...")

    iso = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=200,
    )
    flags = iso.fit_predict(features.values)
    # higher = more anomalous
    scores = -iso.score_samples(features.values)

    is_anomaly = pd.Series(flags == -1, index=features.index)
    score_series = pd.Series(scores, index=features.index)

    n = int(is_anomaly.sum())
    print(f"  Flagged {n} unusual days out of {len(features)} "
          f"({n/len(features)*100:.2f}%)")

    # Top 10 most unusual days
    top10 = score_series.nlargest(10)
    print(f"\n  Top 10 most unusual days:")
    has_volume = "volume_ratio" in features.columns
    header = f"  {'Date':<12}{'Return':>9}{'HL range':>11}"
    if has_volume:
        header += f"{'Vol ratio':>12}"
    header += f"{'Score':>10}"
    print(header)
    print("  " + "-" * 56)
    for date in top10.index:
        ret = features.loc[date, "log_return"]
        hl = features.loc[date, "hl_range"]
        line = f"  {str(date.date()):<12}{ret*100:>+7.2f}%   {hl*100:>7.2f}%"
        if has_volume:
            vr = features.loc[date, "volume_ratio"]
            line += f"    {vr:>6.2f}x"
        line += f"     {score_series[date]:.3f}"
        print(line)

    return is_anomaly


# ----------------------------- INTERACTIVE CHART ----------------------------- #

def create_interactive_chart(data, anomalies, rolling_vol, ticker):
    print(f"\n[3/3] Building interactive chart...")

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=(
            "Price with flagged anomalies",
            "Volume",
            "Rolling Volatility (21-day, annualized)",
        ),
        vertical_spacing=0.06,
        row_heights=[0.5, 0.25, 0.25],
    )

    # Price line
    fig.add_trace(
        go.Scatter(x=data.index, y=data["Close"],
                   mode="lines", name="Close",
                   line=dict(color="steelblue", width=1.5)),
        row=1, col=1,
    )

    # Anomaly markers
    anomaly_idx = anomalies[anomalies].index
    if len(anomaly_idx) > 0:
        fig.add_trace(
            go.Scatter(
                x=anomaly_idx, y=data.loc[anomaly_idx, "Close"],
                mode="markers", name="Anomaly",
                marker=dict(color="red", size=9, symbol="circle",
                            line=dict(color="darkred", width=1)),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>"
                              "Price: $%{y:.2f}<extra></extra>",
            ),
            row=1, col=1,
        )

    # Volume bars
    if "Volume" in data.columns:
        anomaly_set = set(anomaly_idx)
        colors = ["crimson" if d in anomaly_set else "lightsteelblue"
                  for d in data.index]
        fig.add_trace(
            go.Bar(x=data.index, y=data["Volume"],
                   name="Volume", marker_color=colors, showlegend=False),
            row=2, col=1,
        )

    # Rolling volatility
    fig.add_trace(
        go.Scatter(x=rolling_vol.index, y=rolling_vol * 100,
                   mode="lines", name="21d Vol",
                   line=dict(color="purple", width=1.5), showlegend=False),
        row=3, col=1,
    )

    fig.update_layout(
        title=f"{ticker} — ML Signals (anomalies + volatility)",
        height=900,
        hovermode="x unified",
        template="plotly_white",
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="Vol (%)", row=3, col=1)

    output = f"{ticker}_ml_signals.html"
    fig.write_html(output)
    print(f"  Saved: {output}")
    return output


# ----------------------------- MAIN ----------------------------- #

def main():
    ticker, period, contamination = get_user_input()
    data = download_data(ticker, period)

    rolling_vol = calculate_volatility(data)

    features = prepare_features(data)
    if len(features) < 50:
        print("Error: not enough data points for ML (need at least 50).")
        sys.exit(1)

    anomalies = detect_anomalies(features, contamination)

    # Align anomalies index to full data range
    aligned = pd.Series(False, index=data.index)
    aligned.loc[anomalies.index] = anomalies.values

    chart_file = create_interactive_chart(data, aligned, rolling_vol, ticker)

    print("\n" + "=" * 60)
    print(f"Done! Open {chart_file} in your browser to explore the chart.")
    print("=" * 60)


if __name__ == "__main__":
    main()                                                                                  