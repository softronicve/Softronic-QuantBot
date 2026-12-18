# QuantBot 2.0 paper comparison

## Daily Telegram comparison

Create a private .env.telegram file next to docker-compose.yml with mode 600.
Set BOT_TELEGRAM__BOT_TOKEN from BotFather. Send /start to the bot, then run

    docker compose --profile comparison up -d --build --no-deps comparison
    docker compose exec -T comparison python -m src.engine.notifier --chats

Add BOT_TELEGRAM__CHAT_ID for your intended chat to .env.telegram and run

    docker compose --profile comparison up -d --no-deps --force-recreate comparison
    docker compose exec -T comparison python -m src.engine.notifier --test

Only the comparison service reads this file. A completed forward day triggers
one Spanish summary for the six DRY_RUN accounts, including quiet days.
Waiting accounts skip delivery. The watcher checks every 15 minutes and
retries failures until the next UTC day. Successful sends are remembered in
the comparison volume. An ambiguous network timeout can still cause a duplicate.

## Six-account DRY_RUN deployment

From the existing Compose project directory, rebuild both services to
install the dashboard and the read-only comparison volume mount.

    docker compose --profile comparison up -d --build quantbot comparison
    docker compose logs --tail 30 comparison
    docker compose exec -T comparison cat /app/data/v2/forward/results.csv

Open `http://127.0.0.1:8770/?panel=comparison` or enter CMP in the dashboard.
Select a version to inspect open positions and closed trades. Drawdowns
use daily closing equity relative to its running peak. The worker publishes
one atomic dashboard.json after all six accounts finish. Keep the same project
name and volumes. Recreate comparison after replacing the quantbot container
because they share a network namespace. Stop it with
`docker compose --profile comparison stop comparison`.

The optional worker reads the completed DRY_RUN dashboard through loopback.
It owns a separate comparison-data volume and downloads 1,248 public monthly
archives from data.binance.vision on first startup. Missing archives retry
after 15 minutes. It needs the original 12 symbols and continuous closed
bars from December 2026 onward. For a late installation beyond the rolling
panel window restore the comparison volume including the panel.csv caches.

The forward CSV starts with six waiting accounts, each at 10,000 USDT.
December 18, 2026 UTC is the first simulated trading day. The December 19
cycle supplies its completed candle. The paper folder is historical replay.
Daily decisions, fills, positions and curves live alongside the forward CSV
once data is available. Forward funding is estimated at zero.

long025 and long050 retain the V2 bull-regime trend longs and their original
ranking, stops and exits. They skip shorts and mean reversion. The ablation
scales the entire sizing balance by 0.25 or 0.50. This gives stop-risk
budgets of 0.25% or 0.50%, per-symbol notional caps of 2.5% or 5%, portfolio
heat caps of 1% or 2%, and gross entry caps of 25% or 50%. The four
reference accounts retain their own original budgets.

## 2.2 capital preservation experiment

The comparison now runs four DRY_RUN accounts. Version 2.2 allows only
long breakouts in a BTC bull regime with rising 100-day averages and
ATR(14)/ATR(100) at most 1.3 on BTC and the candidate. Losing the BTC
filter flattens the book at the next open. New position and portfolio
limits start at half the original size and fall to a quarter at 3%
drawdown. A 6% close-to-peak loss locks that simulation until its end
and exits at the next open. Gaps and costs can exceed the trigger.

Run the downloader again to include January–July 2021. The new retrospective
test in v22-holdout covers May through December 2021. v22-stress doubles
the costs. Each evaluation starts flat and resets its peak. Versions 1–2.1
use the previous rules. Prior project research and fixed-basket selection
limit independence. The prospective comparison starts December 18, 2026.

Run python -m src.strategies.research.macro_context after downloading.
It caches four FRED series under data/v2 and writes macro.csv. Friday
weeks use percentage returns for Nasdaq and the broad dollar, differences
for the two-year yield and VIX, and close-to-close futures returns.
Following pairs the indicator change with next week's crypto return.
Close times differ across markets. These revised historical series are
descriptive only and never drive trades.

## 2.1 experiment, 17 December 2026

The same commands now compare three independent paper accounts. Version 2.1
retains trend longs. For trend shorts require falling 100-day averages over
10 days on both BTC and the asset, with asset close below its 20-day average
below its 100-day average. For reversions require a daily turn toward the
mean, a 10-day change in the slow average within one ATR and average
separation within two ATR. Both filters reject ATR(14)/ATR(100) above 1.3
on either BTC or the instrument. Exits are unchanged.

Under data/v2, holdout-results covers 2022–2023 using earlier bars for
warm-up. This retrospective sample was excluded from 2.0 comparisons but
may overlap older project research. The fixed basket introduces selection
bias. stress-results doubles per-side costs. reference-results covers the
previously examined 2024 through November 2026 period. Each results.csv
marks open positions at closing prices. Short statistics count closed trend
shorts only. The reversal group includes both sides.

The watcher also writes forward/results.csv using separate flat accounts
starting 18 December UTC. It needs the completed December 18 candle from
the next day's report for the first valuation. Forward funding is estimated
at zero. The watcher runs in the local session and must be restarted after
a reboot. There is no automatic switch to live trading.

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
