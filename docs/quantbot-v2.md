# QuantBot 2.0 paper comparison

Run from the repository root with the project requirements installed.

    python -m src.strategies.research.v2_data
    python -m src.strategies.research.compare_v2
    python -m src.strategies.research.compare_v2 --watch

The first command caches monthly USD-M futures archives for the twelve measured symbols from August 2022 through November 2026. The second writes the fixed benchmark to data/v2/comparison. The optional watcher reads only the local panel on port 8770 and requires a completed DRY_RUN report. Use --panel for a single update. Stop the watcher with Ctrl+C or end its process. It runs only while the computer and process are running. Refresh before the panel's rolling history expires. The paper ledger in data/v2/paper replays from 2024 with its own 10,000 USDT. Post-archive funding is assumed zero.

Signals use completed daily candles and next-open fills. V1 models the 20/10 long breakout. V2 requires BTC above its 100-day mean and up over 5% in 20 days for bullish conditions, and the inverse for bearish conditions. Rank directional breakouts by 20-day momentum. In the remaining regime fade deviations beyond two ATR from the 20-day mean, exiting at the mean or after five days. Both models use 2 ATR(100) stops, 1% risk, 10% per symbol, 4% heat and 1x gross entry limits. Audit dates are fill days and signal closes belong to the preceding day.

Allow 0.30% per side for combined trading costs. Approximate funding with the daily sum times opening notional, including on days with intraday stops. Ignore contract rounding, minimum order values, latency and partial fills. Open positions are marked to market. Results are sensitive to the fixed basket and parameter choices. Annual forward windows start flat with prior history for indicators and fixed rules. The continuous equity curves carry positions between years.

| January 2024 through November 2026 | V1 | V2 |
|---|---:|---:|
| Final equity (USDT) | 12262.37 | 10757.59 |
| Maximum drawdown | 25.07% | 29.35% |
| Closed trades | 102 | 256 |
| Open positions | 0 | 4 |

The two versions share a research simulator. Its baseline approximates the deployed rules. The watcher cannot submit orders or modify the original ledger.
