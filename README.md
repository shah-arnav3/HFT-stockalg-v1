# HFT-stockalg-v1

Intraday algorithmic trading system for US equities, built on the [Alpaca](https://alpaca.markets/) brokerage API. The system consists of a live trading bot and a bar-by-bar backtesting engine that share the same signal and risk logic.

## Overview

The strategy blends mean-reversion (80%) with volume-confirmed momentum (20%) on 1-minute OHLCV bars. Positions are sized by signal strength and subject to a layered exit hierarchy: hard stop-loss, trailing stop, take-profit, max holding period, and signal reversal.

The backtest engine runs four distinct entry strategies (MA trend, momentum burst, range breakout, and mean-reversion bounce) with ATR-based risk management and two-stage partial profit-taking.

## Files

| File | Description |
|------|-------------|
| `trading_algorithm.py` | Live trading bot — connects to Alpaca, runs a 60-second async loop during market hours |
| `diagnostic.py` | Backtest engine — bar-by-bar simulation across multiple symbols with performance analytics |
| `working_backtest_results.png` | Sample output from the backtest engine |
| `.env` | API credentials (not committed — see setup below) |

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/shah-arnav3/HFT-stockalg-v1.git
cd HFT-stockalg-v1
```

**2. Create and activate a virtual environment**
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install alpaca-py pandas numpy matplotlib python-dotenv
```

**4. Add your Alpaca credentials**

Create a `.env` file in the project root:
```
APCA_API_KEY_ID=your_key_here
APCA_API_SECRET_KEY=your_secret_here
```

Credentials are for Alpaca's paper trading environment by default (`paper=True` in `TradingConfig`). Change to live by setting `paper=False`.

## Usage

**Run the backtest**
```bash
python diagnostic.py
```
Outputs per-symbol and combined performance metrics to the console and saves a 6-panel chart as `optimized_backtest_v3.png`.

**Run the live bot**
```bash
python trading_algorithm.py
```
The bot only places orders during NYSE market hours (9:35 AM – 3:45 PM ET, Mon–Fri). All activity is logged to `trading_v10.log` and completed trades are written to `trades_v10.csv`.

## Configuration

All parameters are centralized in `TradingConfig` (live) and `OptimizedConfig` (backtest). Key values:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `buy_threshold` | 0.10 | Minimum signal to open a position |
| `stop_loss_pct` | 1.5% | Hard stop below entry |
| `take_profit_pct` | 2.5% | Take-profit above entry |
| `trailing_stop_pct` | 1.0% | Trail gap once activated |
| `base_position_dollars` | $10,000 | Standard position size |
| `max_daily_loss_dollars` | $1,000 | Daily loss circuit breaker |
| `max_trades_per_day` | 10 | Daily trade cap |

## Risk Controls

- Position size scales down after 2+ consecutive losses and when approaching the daily loss cap
- All trading halts if daily loss, consecutive loss, or daily trade limits are breached
- Entries are blocked when bid-ask spread exceeds 20 bps
- The live bot uses `asyncio` and catches all exceptions to trigger a clean shutdown before exiting

## Disclaimer

This project is for educational purposes. Paper trading only by default. Past backtest performance does not guarantee live results.