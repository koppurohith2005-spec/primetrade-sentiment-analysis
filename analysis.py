"""
================================================================================
 Trader Behavior vs. Bitcoin Market Sentiment - Analysis Pipeline
================================================================================
Datasets:
  1. fear_greed_index.csv   - Daily Bitcoin Fear & Greed Index (date, classification)
  2. historical_data.csv    - Hyperliquid perpetual DEX trade history
                               (account, coin, price, size, side, direction,
                               closed PnL, fees, timestamps, ...)

Goal: Explore the relationship between trader performance/behavior and market
sentiment, surface hidden patterns, and produce actionable insights.

Run:  python analysis.py
Outputs:
  data_out/trades_tagged.csv               trade-level data + sentiment tag
  data_out/daily_metrics.csv               one row per trading day
  data_out/daily_summary_by_sentiment.csv  daily metrics averaged by sentiment bucket
  data_out/trade_summary_by_sentiment.csv  trade-level metrics by sentiment bucket
  data_out/long_short_ratio_by_sentiment.csv
  charts/*.png                             6 supporting visualizations
================================================================================
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

FG_PATH = "fear_greed_index.csv"
HD_PATH = "historical_data.csv"
OUT_DATA = "data_out"
OUT_CHARTS = "charts"
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_CHARTS, exist_ok=True)

SENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
REALIZED_DIRS = {"Close Long", "Close Short", "Sell", "Short > Long", "Long > Short",
                  "Auto-Deleveraging", "Liquidated Isolated Short", "Settlement"}

# =============================================================================
# 1. LOAD & CLEAN
# =============================================================================
def load_and_merge():
    fg = pd.read_csv(FG_PATH)
    hd = pd.read_csv(HD_PATH)

    fg["date"] = pd.to_datetime(fg["date"]).dt.date

    # Timestamp IST column is precise to the minute (DD-MM-YYYY HH:MM); the raw
    # "Timestamp" (unix, float) column loses precision to scientific notation
    # for some rows, so Timestamp IST is used as the source of truth for date.
    hd["datetime"] = pd.to_datetime(hd["Timestamp IST"], format="%d-%m-%Y %H:%M")
    hd["date"] = hd["datetime"].dt.date

    trades = hd.merge(fg[["date", "value", "classification"]], on="date", how="left")
    unmatched_pct = trades["classification"].isna().mean() * 100
    print(f"Trades with no matching sentiment date: {unmatched_pct:.2f}%")
    trades = trades.dropna(subset=["classification"]).copy()

    # Only "closing" / realizing legs carry a nonzero Closed PnL. Opening legs
    # (Open Long / Open Short / Buy) are structurally 0 until the position closes.
    trades["is_realized"] = trades["Direction"].isin(REALIZED_DIRS)
    trades["is_win"] = trades["Closed PnL"] > 0
    trades["is_open_long"] = trades["Direction"] == "Open Long"
    trades["is_open_short"] = trades["Direction"] == "Open Short"
    trades["classification"] = pd.Categorical(trades["classification"], categories=SENT_ORDER, ordered=True)
    return trades


def build_daily(trades, fg_lookup):
    realized = trades[trades["is_realized"]]

    daily = trades.groupby("date").agg(
        trade_count=("Trade ID", "count"),
        volume_usd=("Size USD", "sum"),
        unique_accounts=("Account", "nunique"),
        open_long_count=("is_open_long", "sum"),
        open_short_count=("is_open_short", "sum"),
        buy_count=("Side", lambda s: (s == "BUY").sum()),
        sell_count=("Side", lambda s: (s == "SELL").sum()),
        avg_trade_size_usd=("Size USD", "mean"),
        total_fees=("Fee", "sum"),
    ).reset_index()

    daily_realized = realized.groupby("date").agg(
        realized_trades=("Trade ID", "count"),
        total_closed_pnl=("Closed PnL", "sum"),
        avg_closed_pnl=("Closed PnL", "mean"),
        win_count=("is_win", "sum"),
    ).reset_index()
    daily_realized["win_rate"] = daily_realized["win_count"] / daily_realized["realized_trades"]

    daily = daily.merge(daily_realized, on="date", how="left")
    daily["long_open_ratio"] = daily["open_long_count"] / (daily["open_long_count"] + daily["open_short_count"]).replace(0, np.nan)
    daily["buy_ratio"] = daily["buy_count"] / (daily["buy_count"] + daily["sell_count"]).replace(0, np.nan)

    daily = daily.merge(fg_lookup, on="date", how="inner")
    daily["classification"] = pd.Categorical(daily["classification"], categories=SENT_ORDER, ordered=True)
    return daily.sort_values("date")


# =============================================================================
# 2. SEGMENT STATS + HYPOTHESIS TESTS
# =============================================================================
def segment_stats(trades, daily):
    realized = trades[trades["is_realized"]]

    daily_summary = daily.groupby("classification", observed=True).agg(
        n_days=("date", "count"),
        avg_trade_count=("trade_count", "mean"),
        avg_volume_usd=("volume_usd", "mean"),
        avg_total_pnl=("total_closed_pnl", "mean"),
        avg_win_rate=("win_rate", "mean"),
        avg_long_open_ratio=("long_open_ratio", "mean"),
        avg_buy_ratio=("buy_ratio", "mean"),
        avg_trade_size=("avg_trade_size_usd", "mean"),
    ).reindex(SENT_ORDER)

    trade_summary = realized.groupby("classification", observed=True).agg(
        n_realized_trades=("Trade ID", "count"),
        win_rate=("is_win", "mean"),
        avg_pnl=("Closed PnL", "mean"),
        median_pnl=("Closed PnL", "median"),
        total_pnl=("Closed PnL", "sum"),
        avg_size_usd=("Size USD", "mean"),
    ).reindex(SENT_ORDER)

    opens = trades[trades["Direction"].isin(["Open Long", "Open Short"])]
    pos_summary = (opens.groupby("classification", observed=True)["Direction"]
                   .value_counts(normalize=True).unstack().reindex(SENT_ORDER))

    daily_summary.to_csv(f"{OUT_DATA}/daily_summary_by_sentiment.csv")
    trade_summary.to_csv(f"{OUT_DATA}/trade_summary_by_sentiment.csv")
    pos_summary.to_csv(f"{OUT_DATA}/long_short_ratio_by_sentiment.csv")

    print("\n=== Statistical tests ===")
    for col in ["trade_count", "volume_usd", "total_closed_pnl", "win_rate", "long_open_ratio"]:
        sub = daily.dropna(subset=[col, "value"])
        r, p = stats.pearsonr(sub["value"], sub[col])
        print(f"Pearson corr(sentiment_value, {col}): r={r:+.3f}, p={p:.4g}, n={len(sub)}")

    groups = [realized.loc[realized["classification"] == c, "Closed PnL"].dropna() for c in SENT_ORDER]
    f_stat, p_val = stats.f_oneway(*groups)
    print(f"One-way ANOVA (Closed PnL ~ sentiment bucket): F={f_stat:.3f}, p={p_val:.4g}")

    ct = pd.crosstab(opens["classification"], opens["Direction"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    print(f"Chi-square (Open direction ~ sentiment bucket): chi2={chi2:.2f}, p={p_chi:.4g}, dof={dof}")

    return daily_summary, trade_summary, pos_summary


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    fg_full = pd.read_csv(FG_PATH)
    fg_full["date"] = pd.to_datetime(fg_full["date"]).dt.date

    trades = load_and_merge()
    trades.to_csv(f"{OUT_DATA}/trades_tagged.csv", index=False)

    daily = build_daily(trades, fg_full[["date", "value", "classification"]])
    daily.to_csv(f"{OUT_DATA}/daily_metrics.csv", index=False)

    segment_stats(trades, daily)
    print("\nDone. See data_out/ for tables. Run chart script separately to regenerate figures.")
