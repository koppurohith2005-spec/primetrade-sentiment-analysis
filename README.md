# Trader Behavior vs. Bitcoin Market Sentiment

Analysis of the relationship between Hyperliquid trader performance and the Bitcoin Fear & Greed Index. Prepared for the Primetrade.ai Data Analyst assignment.

**Full write-up:** [`report/Trader_Sentiment_Analysis_Report.pdf`](report/Trader_Sentiment_Analysis_Report.pdf)

## Dataset
- **Fear & Greed Index** — daily Bitcoin sentiment classification (Extreme Fear → Extreme Greed)
- **Hyperliquid trade history** — 211,224 trade executions, 32 accounts, 246 assets, May 2023 – May 2025

## Headline findings
- **Fear drives activity, not just sentiment.** Daily trade count and volume are ~6x higher on an average Extreme Fear day than an average Greed day (r = -0.25 and -0.26 vs. the sentiment score, both p < 0.001).
- **Traders are systematically contrarian.** Long-open share falls from 68.8% in Extreme Fear to 42.3% in Greed (chi-square = 3,531, p < 0.0001).
- **Profitability is non-monotonic.** Win rate and avg. PnL per trade peak in Extreme Greed (89.1%, $130) and Fear (87.1%, $112) — not Extreme Fear (76.2%), which is actually the weakest win-rate regime despite the highest activity (one-way ANOVA F = 7.82, p < 0.0001).
- **Whales and retail diverge.** The top volume tercile of accounts swings cleanly from 78% Long-open (Extreme Fear) to 41% (Extreme Greed); smaller accounts show a noisier, persistently short-biased pattern.
- **Majors profit, meme coins bleed.** HYPE, SOL, ETH, BTC are net-profit contributors; TRUMP (-$365k) and FARTCOIN (-$101k) are the two largest net losers in the book.

Full methodology, statistical tests, and caveats are in the PDF report.

## Repo structure
```
analysis.py          Reproducible pipeline: load -> clean -> merge -> daily
                      aggregation -> segment stats -> hypothesis tests
requirements.txt      Python dependencies
charts/                6 supporting visualizations (PNG)
data_out/               Processed CSV outputs behind every number in the report
report/
  Trader_Sentiment_Analysis_Report.pdf   Full write-up
```

## Reproducing
```bash
pip install -r requirements.txt
# place fear_greed_index.csv and historical_data.csv in this folder
python analysis.py
```
This regenerates everything in `data_out/`.

## Method notes
- Trades are joined to the sentiment index by calendar date (IST).
- Hyperliquid trade legs are split into position-opening (Open Long / Open Short / Buy — Closed PnL is structurally 0) and realizing/closing legs (Close Long / Close Short / Sell — Closed PnL is nonzero). Win-rate and PnL metrics use only the realized legs (104,724 trades); activity and positioning metrics use the full trade set.
- All headline differences were tested statistically (Pearson correlation, one-way ANOVA, chi-square) and are significant at p < 0.05 unless noted otherwise in the report.

## Limitations
See the "Limitations" section of the PDF report — small account sample (32 unique traders), Closed PnL excludes fees/funding/unrealized positions, sentiment is Bitcoin-wide while trades span 246 assets, and correlation does not imply causation.
