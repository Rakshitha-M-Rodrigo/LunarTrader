# LunarTrader

An automated trading bot for natural gas futures (MNG — Micro Henry Hub, NYMEX) via Interactive Brokers.

---

> **DISCLAIMER**
>
> LunarTrader is an **automated trading system**. Trading futures involves **substantial risk of loss** and is not appropriate for all investors. You may lose more than your initial deposit.
>
> - Always **paper trade first** and validate the bot's behaviour thoroughly before risking real capital.
> - Run on a paper account for a minimum of two weeks and confirm results match your manual analysis before switching to a live account.
> - Past backtest results do not guarantee future performance.
> - This software is provided for educational and research purposes only. It is **not financial advice**. The author is not responsible for any trading losses.

---

## Features

- 🤖 Three production-ready trading strategies: Opening Range Breakout, Trend Line Swing, and VWAP Bounce
- Risk engine that acts as a mandatory gate — every signal is sized and approved before reaching the broker
- Crash-persistent daily kill switch: P&L is written to disk, so a restart cannot bypass the loss limit
- Bracket orders (entry + stop + target) placed atomically — a crash cannot leave an unprotected position
- Live bar streaming from IB Gateway with warm-up history for indicators
- Backtest engine using the exact same strategy code as live trading (no separate backtest path)
- Portfolio tracker with realised/unrealised P&L and end-of-day session summary
- 📣 Real-time notifications to Telegram and Discord on every fill, close, kill-switch trigger, error, and EOD summary
- Configuration via a single `.env` file with sensible defaults for paper trading

---

## Architecture Overview

```
IB Gateway (port 4002)
        │
        ▼
  [ IBKRFeed ]          Live 5-second real-time bars → aggregated to 5-minute OHLCV
        │                  Warm-up: 200 bars of history loaded on connect
        ▼
  [ Strategy ]          on_bar(bars_df) → Signal | None
        │                  Signal carries: side, entry, stop_loss, take_profit, strategy name
        ▼
  [ RiskEngine ]        approve(signal, equity, positions, margin) → Order | None
        │                  Sizes contracts, checks limits, may block on kill switch
        ▼
  [ IBKRBroker ]        place_bracket(order) → list[Fill]
        │                  Bracket = entry + stop-loss + take-profit (atomic)
        ▼
  [ PortfolioTracker ]  on_fill(fill) / on_close(symbol, price) → ClosedTrade
        │                  Tracks open positions, realised P&L, daily session state
        ▼
  [ NotificationDispatcher ]
                         on_fill / on_close / on_error / on_session_summary
                         → Telegram + Discord (independently, in parallel)
```

---

## Strategies

### Opening Range Breakout (ORB)

The first `opening_range_minutes` of the session define the opening range. Once locked, the strategy watches for a bar close above the OR high (long) or below the OR low (short). Stops are placed inside the range by a configurable buffer; the target is set at entry ± risk × R:R ratio. One trade per session — the position is always flat before session close.

**Timeframe**: Intraday (5-minute bars). **Use case**: Day trades on MNG.

| Parameter | Default | Description |
|---|---|---|
| `opening_range_minutes` | `30` | Length of the opening range window in minutes |
| `bar_minutes` | `5` | Bar resolution |
| `rr_ratio` | `2.0` | Reward-to-risk ratio for the take-profit |
| `tick_size` | `0.001` | Instrument tick size (MNG = 0.001) |
| `stop_buffer_ticks` | `2` | How many ticks inside the range the stop sits |
| `session_open` | `09:00 NY` | Exchange session open time |
| `close_by` | `14:30 NY` | Force-flat time — always flat before this |
| `vwap_filter` | `False` | When `True`, only take breakouts aligned with intraday VWAP trend |

---

### Trend Line Swing

Trend lines are defined as two anchor points (date, price) and projected forward by linear interpolation. A support bounce — price tags the line from above then closes back above it — generates a LONG signal. A support breakdown generates a SHORT. Stops are placed beyond the line; the target is either the next opposing trend line or R:R ratio × risk. Positions are held for days to weeks and are not force-flattened at session end.

**Timeframe**: Daily/weekly bars. **Use case**: Swing trades following hand-drawn trend lines from TradingView analysis.

| Parameter | Default | Description |
|---|---|---|
| `trendlines` | `[]` | List of `TrendLine` objects (see example below) |
| `bounce_tolerance_pct` | `0.005` | How close price must come to the line to qualify as a tag (0.5%) |
| `rr_ratio` | `2.5` | Reward-to-risk when no opposing line is nearby |
| `stop_buffer_pct` | `0.008` | Stop placed this far beyond the line (0.8%) |

---

### VWAP Bounce

Two modes share one class. **Day mode**: VWAP resets at market open each session; enter on pullbacks to VWAP that bounce (long) or reject (short). Stop at the ±1σ band; target at ±2σ or R:R ratio. Force-flat before session close — no overnight. **Swing mode**: VWAP anchored to a user-defined significant date (swing low, breakout date, key support test); enter on daily bounces or decisive breakdowns. Wide stops, multi-day holds, no force-flat.

The class also exposes `current_vwap`, `vwap_upper`, `vwap_lower`, and `vwap_trend` after each bar — these are used by the ORB strategy's optional VWAP filter.

**Timeframe**: 5-minute bars (day mode) or daily bars (swing mode). **Use case**: Day trades and swing trades.

| Parameter | Default | Description |
|---|---|---|
| `mode` | `"day"` | `"day"` (intraday, resets daily) or `"swing"` (anchored) |
| `bar_minutes` | `5` | Bar resolution. Used in day mode. |
| `rr_ratio` | `2.0` | Reward-to-risk ratio |
| `touch_tolerance_std` | `0.5` | Price must come within this many σ of VWAP to qualify as a touch |
| `std_bands` | `1.0` | σ multiple for stop placement |
| `close_by` | `14:30 NY` | Day mode force-flat time |
| `anchor_date` | `""` | Swing mode only — ISO date `"YYYY-MM-DD"` for VWAP anchor |
| `min_bounces` | `1` | Minimum prior touches before taking a bounce trade |

---

## Risk Management

The `RiskEngine` is a mandatory gate between every signal and execution. `RiskEngine.approve()` must return an `Order` for any trade to proceed. It will return `None` — blocking the trade — if any rule is violated.

| Rule | Value | Notes |
|---|---|---|
| Max risk per trade | 1% of account equity | Configurable via `MAX_RISK_PER_TRADE_PCT` |
| Daily loss limit (kill switch) | 3% daily loss | Blocks all new entries for the remainder of the session |
| Kill switch persistence | `logs/risk_state.json` | Survives restarts — cannot be bypassed by restarting the bot |
| Max open positions | 2 simultaneously | Configurable via `MAX_OPEN_POSITIONS` |
| Max contracts per symbol | 5 (MNG) | Configurable via `MAX_CONTRACTS_PER_SYMBOL` |
| ORB / VWAP day overnight | Forbidden | Force-flat at 14:30 NY enforced by both strategy and risk engine |
| Swing strategy overnight | Allowed | TrendLineSwing and VWAPBounce swing mode may hold overnight |

**MNG contract sizing formula**: `contracts = floor($risk_per_trade / (ticks_at_risk × $1.00/tick))`

MNG specs: tick size = 0.001, tick value = $1.00, approximate initial margin ≈ $341/contract.

---

## Prerequisites

- **Python 3.12+**
- **Interactive Brokers account** (paper account is sufficient to start)
- **IB Gateway** (recommended over TWS for automated trading — lighter, stable API connection)
- **NYMEX real-time data subscription** — required to receive live MNG bars. Without it, IBKR delivers delayed data. Check your account's market data subscriptions in the IBKR Client Portal.

### IB Gateway paper trading setup

1. Download and install [IB Gateway](https://www.interactivebrokers.com/en/trading/ibgateway-stable.php).
2. Log in with your paper trading credentials (separate username from your live account).
3. In IB Gateway: **Configure → Settings → API → Enable ActiveX and Socket Clients**.
4. Set **Socket port** to `4002` (paper default).
5. Check **Allow connections from localhost only**.
6. Leave **Read-Only API** unchecked — the bot needs to place orders.
7. Click **OK** and confirm the gateway shows **Connected** status.

---

## Installation

```bash
git clone https://github.com/Rakshitha-M-Rodrigo/LunarTrader.git
cd LunarTrader

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Open .env and fill in your values — see Configuration below
```

---

## Configuration

All configuration is via `.env`. Copy `.env.example` to `.env` and edit the values. Never commit `.env`.

### IBKR

| Variable | Default | Description |
|---|---|---|
| `IBKR_HOST` | `127.0.0.1` | IB Gateway / TWS host |
| `IBKR_PORT` | `7497` | `4002` = Gateway paper, `4001` = Gateway live, `7497` = TWS paper, `7496` = TWS live |
| `IBKR_CLIENT_ID` | `1` | TWS API client ID. The data feed uses `CLIENT_ID + 1` to avoid socket collision. |

### Broker — Alpaca (optional, equities)

| Variable | Default | Description |
|---|---|---|
| `ALPACA_API_KEY` | — | Alpaca API key |
| `ALPACA_SECRET_KEY` | — | Alpaca API secret |
| `ALPACA_BASE_URL` | `https://paper-api.alpaca.markets` | Switch to live URL for production |

### Exchange — Crypto (optional)

| Variable | Default | Description |
|---|---|---|
| `BINANCE_API_KEY` | — | Binance API key |
| `BINANCE_SECRET_KEY` | — | Binance API secret |
| `BINANCE_TESTNET` | `true` | Set to `false` for live trading |

### Data Vendors (optional)

| Variable | Description |
|---|---|
| `POLYGON_API_KEY` | Polygon.io — equities + options historical/live data |
| `QUANDL_API_KEY` | Quandl — commodity futures historical data |

### Notifications (optional)

| Variable | Default | Description |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — | Bot token from @BotFather |
| `TELEGRAM_CHAT_ID` | — | Target chat ID for alerts |
| `DISCORD_WEBHOOK_URL` | — | Discord channel webhook URL |
| `DISCORD_USERNAME` | `LunarTrader` | Display name for Discord messages |

### App

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | `DEBUG` | `INFO` | `WARNING` | `ERROR` |
| `ENVIRONMENT` | `paper` | `paper` or `live` — controls alert labelling and guards |

### Risk (override in `.env` for tuning)

| Variable | Default | Range | Description |
|---|---|---|---|
| `MAX_RISK_PER_TRADE_PCT` | `0.01` | `0.001–0.05` | Fraction of equity to risk per trade |
| `DAILY_LOSS_LIMIT_PCT` | `0.03` | `0.01–0.10` | Kill switch threshold |
| `MAX_OPEN_POSITIONS` | `2` | `1–10` | Max simultaneous open positions |
| `MAX_CONTRACTS_PER_SYMBOL` | `5` | `1–50` | Hard cap per symbol |

---

## Running the Bot

1. **Start IB Gateway** and confirm it shows a live paper account connection on port 4002.

2. **Activate your virtual environment:**
   ```bash
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. **Run LunarTrader:**
   ```bash
   python main.py
   ```

4. **What to expect in the logs:**
   ```
   INFO  LunarTrader starting — environment: paper
   INFO  IBKRBroker connected to 127.0.0.1:4002
   INFO  IBKRFeed subscribing to MNG (5m bars), loading 200 bar history...
   INFO  Feed running — waiting for bars
   ```
   Once bars start arriving, the ORB strategy begins building the opening range. You will see a log entry each time a bar is processed. When a signal fires and the risk engine approves it, a bracket order is placed and a notification fires.

5. **EOD summary**: At 4:00 PM NY time, the dispatcher sends a full session summary to Telegram and Discord (if configured), then resets the strategy and portfolio tracker for the next session.

### 4H swing runner (TrendlineBreak4H on MGC)

Separate process from `main.py`. It uses `ibkr_client_id + 10` and runs one tick 2 minutes after each 4H CME bucket closes (22:00, 02:00, 06:00, 10:00, 14:00 ET). The 17:00 close is handled at the 18:02 reopen, because Globex is halted 17:00–18:00 and over the weekend. If an entry fill isn't confirmed, it is kept as *pending* and adopted (or cancelled) on the next tick. A dropped IBKR connection is never read as a closed position.

```bash
python swing_main.py --once     # single tick: check contract resolution + history length
python swing_main.py            # run continuously
```

- Entry is a market bracket (stop + 10R target, both GTC). The stop is moved at the broker after each 4H close (3×ATR chandelier).
- State is kept in `logs/swing_4h_MGC.json`. Do not delete it while a position is open: it is how a restart resumes trailing.
- If IBKR shows an MGC position the runner did not open, it alerts and leaves it alone.
- `--symbol 1OZ` (1-ounce gold, 1/10 of MGC) suits smaller accounts. At 1% risk, MGC needs roughly $40k equity for its median stop.
- Contract rolls are automatic. Metals hold only G/J/M/Q/V/Z and roll 7 days before the delivery month (ahead of first notice). MNG rolls 5 days before last trade. On a roll the runner flattens the old month, then re-enters the next month through `RiskEngine.approve()` with stop and target shifted by the spread between the months.
- MNG is refused by `swing_main.py`: its 4H backtest failed (2022–24 profit factor 0.58 on the NG chart, 0.34 on its own). See `scripts/research_universe.py`.
- 1OZ trades from MGC's chart (`SIGNAL_SOURCE` in `swing_main.py`); levels are converted with `IBKRBroker.cross_basis`.
- Exits: chandelier trail 3 ATR, 4R take-profit, 0.75-ATR stop buffer. Asian-bar (22:00–02:00 ET) signals need ≥ 2× that session's usual volume.
- Universe study and small-account simulation: `python scripts/research_universe.py --equity 2150 --risk-pct 0.02`. 1h data: `scripts/databento_pull_1h.py` (hard `--cap` in USD; raw files cached so nothing is bought twice).
- Research and parity evidence: `scripts/research_run.py`, `scripts/research_robust.py`, `scripts/replay_swing_4h.py`.

---

## Running Tests

```bash
# All 58 unit tests
python -m pytest tests/ -v

# Single module
python -m pytest tests/unit/test_opening_range_breakout.py -v
```

The unit test suite covers: strategy signal logic (ORB, TrendLineSwing, VWAPBounce), risk engine sizing and kill switch math, portfolio P&L calculations, VWAP computation and σ bands, and notification message formatting.

Integration tests (end-to-end paper session) are in `tests/integration/` and are not yet built — they require a live IBKR paper connection.

---

## Notifications Setup

Both channels are optional and independent. The bot runs without either.

### Telegram

1. Open Telegram and message **@BotFather**.
2. Send `/newbot` and follow the prompts to create a bot. Copy the **bot token**.
3. Start a conversation with your new bot (or add it to a group).
4. Visit `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in a browser after sending the bot a message — find your **chat ID** in the `chat.id` field of the response.
5. Set in `.env`:
   ```
   TELEGRAM_BOT_TOKEN=<your-token>
   TELEGRAM_CHAT_ID=<your-chat-id>
   ```

### Discord

1. In your Discord server, go to the target channel → **Edit Channel → Integrations → Webhooks → New Webhook**.
2. Give it a name, copy the **webhook URL**.
3. Set in `.env`:
   ```
   DISCORD_WEBHOOK_URL=<your-webhook-url>
   DISCORD_USERNAME=LunarTrader
   ```

---

## Adding a Trend Line (Swing Strategy)

Define trend lines as two price anchors — the same points you would draw on a TradingView chart. The strategy projects each line forward by linear interpolation to find today's price level.

```python
from bot.strategies.trendline_swing import TrendLine, TrendLineSwing

lines = [
    TrendLine(
        name="NG support 1",
        kind="support",
        p1=("2024-10-01", 2.800),   # (ISO date, price)
        p2=("2025-01-15", 3.100),
    ),
    TrendLine(
        name="NG resistance 1",
        kind="resistance",
        p1=("2024-09-01", 3.500),
        p2=("2025-02-01", 3.200),
    ),
]

strategy = TrendLineSwing(
    symbol="MNG",
    params={
        "trendlines": lines,
        "bounce_tolerance_pct": 0.005,   # 0.5% tolerance for a "tag"
        "rr_ratio": 2.5,
        "stop_buffer_pct": 0.008,        # stop 0.8% beyond the line
    },
)
```

---

## Setting an Anchored VWAP Anchor (Swing Mode)

The anchor date should be a significant turning point visible on your chart — a swing low, the date of a breakout, or a key support test. The VWAP is calculated from that date forward using all daily bars.

```python
from bot.strategies.vwap_bounce import VWAPBounce

strategy = VWAPBounce(
    symbol="MNG",
    params={
        "mode": "swing",
        "anchor_date": "2025-01-06",   # ISO date — the VWAP anchors here
        "rr_ratio": 2.5,
        "touch_tolerance_std": 0.5,
    },
)
```

To change the anchor, update `anchor_date` in the params dict. The VWAP recalculates automatically on the next bar.

---

## Project Structure

```
LunarTrader/
├── main.py                          Entry point: feed → strategy → risk → broker → portfolio → notifications
├── requirements.txt
├── .env.example                     Copy to .env and fill in values
├── bot/
│   ├── config/
│   │   └── loader.py                pydantic-settings Config class, reads .env
│   ├── strategies/
│   │   ├── base.py                  Signal, Side, BaseStrategy ABC
│   │   ├── opening_range_breakout.py  ORB (5m bars, 30-min range, 2:1 R:R)
│   │   ├── trendline_swing.py       Trend line bounce/breakdown (daily/weekly bars)
│   │   └── vwap_bounce.py           VWAP pullback entries (day mode + anchored swing mode)
│   ├── data/
│   │   ├── feeds/
│   │   │   └── ibkr_feed.py         Live 5s real-time bars → 5m aggregated, warm-up history
│   │   └── historical/
│   │       └── ibkr_history.py      Historical OHLCV via ib_async, disk-cached
│   ├── execution/
│   │   └── ibkr_broker.py           Bracket orders (entry + stop + target), paper port 4002
│   ├── risk/
│   │   └── engine.py                Fixed-fraction sizing, daily kill switch, position/contract caps
│   ├── backtest/
│   │   └── engine.py                Bar-replay engine; same strategy code as live
│   ├── portfolio/
│   │   └── tracker.py               Open positions, realised/unrealised P&L, EOD summary
│   ├── notifications/
│   │   ├── base.py                  BaseNotifier ABC
│   │   ├── telegram.py              Telegram Bot API
│   │   ├── discord.py               Discord webhook (auto-splits long messages)
│   │   └── dispatcher.py            Broadcasts all events to all configured channels
│   └── utils/
│       ├── logger.py                Rotating file + console logging
│       ├── time_utils.py            NYMEX timezone helpers
│       └── vwap.py                  intraday_vwap, anchored_vwap, σ bands, trend classifier
├── tests/
│   ├── unit/                        58 unit tests (strategies, risk, portfolio, VWAP, notifications)
│   └── integration/                 End-to-end paper session tests (not yet built)
└── logs/
    ├── risk_state.json              Kill switch persistence (daily P&L state)
    └── lunartrader.log              Rotating application log
```

---

## Roadmap

**Phase 3 — Paper Trading (in progress)**

- [ ] First paper session: connect IB Gateway, run `main.py`, confirm bars and signals flow
- [ ] Backtest ORB + VWAP against historical MNG data (requires live IBKR connection for data pull)
- [ ] Evaluate backtest results and tune strategy parameters

**Phase 4 — Go Live**

- [ ] Two weeks minimum of validated paper trading against a manual trade log
- [ ] Switch port 4002 → 4001 (live IB Gateway)
- [ ] Start with 1 MNG contract — regardless of what the sizing formula says
- [ ] Monitor first live trades; alert on anomalies

**Backlog**

- 📡 TradingView webhook ingress (optional signal source for alerts in Phase 2)
- 📈 TrendLineSwing trailing stop (trail stop as the trend line advances forward in time)
- 📰 EIA report blackout window (block new entries around Thursday natural gas storage reports)
- 🔄 Contract roll logic (auto-detect and roll front-month MNG expiry)
- 🧩 Multi-strategy simultaneous portfolio (ORB + VWAP day + swing all running together)
- 🌐 Additional markets (equities via Alpaca, crypto via CCXT) — after MNG paper trading is stable
- 🖥️ Web dashboard for live position monitoring

---

## License

MIT License. See footer of this file.

Copyright (c) 2026 Rakshitha Rodrigo

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
