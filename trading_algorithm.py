"""
Intraday Mean-Reversion Trading System
A production-ready, async intraday trading bot that connects to the Alpaca
brokerage API to trade a single US equity symbol during regular market hours.

Signal logic
------------
  signal = 0.8 × mean_reversion + 0.2 × volume_momentum
  mean_reversion  = (weighted_MA − price) / price × 40
  volume_momentum = momentum_10 × 10 × (volume_ratio − 1)   [if vol_ratio > 1.2]

  Buy  when signal > 0.10  (configurable via buy_threshold)
  Sell when signal < 0.00  (configurable via sell_threshold)

Exit hierarchy (first condition met wins)
-----------------------------------------
  1. Hard stop-loss          (default −1.5 % from entry)
  2. Trailing stop           (activated at +1 %, trails by 1 %)
  3. Take-profit             (default +2.5 % from entry)
  4. Max holding period      (default 30 min)
  5. Signal reversal exit    (signal drops below sell_threshold after min hold)

Risk controls
-------------
  • Daily loss cap      ($1 000 or configurable)
  • Max trades / day    (10 or configurable)
  • Max consecutive L   (3 or configurable)
  • Spread filter       (skips entry if bid-ask spread > 20 bps)
  • Position sizing     reduces on consecutive losses and near daily-loss cap

Dependencies
------------
  alpaca-trade-api-python, pandas, numpy, python-dotenv

Environment variables required
-------------------------------
  APCA_API_KEY_ID      — Alpaca API key
  APCA_API_SECRET_KEY  — Alpaca secret key

Usage
-----
  python trading_v10.py
"""

import os
import logging
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import warnings

warnings.filterwarnings('ignore')

from dotenv import load_dotenv
load_dotenv()

from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestQuoteRequest,
)
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.requests import (
    MarketOrderRequest,
)
from alpaca.trading.enums import (
    OrderSide,
    TimeInForce,
    OrderStatus,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_v10.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)



@dataclass
class TradingConfig:
    """
    Central configuration for every tunable parameter in the system.

    All monetary thresholds are denominated in USD. Percentages are expressed
    as floats (e.g. 0.015 = 1.5 %).

    Attributes
    ----------
    api_key / secret_key : str
        Alpaca credentials, loaded from environment variables.
    paper : bool
        When True, all orders are routed to Alpaca's paper-trading sandbox.

    Signal thresholds
    -----------------
    buy_threshold : float
        Minimum combined signal value required to open a long position.
    sell_threshold : float
        Signal value below which an open position is eligible for exit (after
        min_holding_period_minutes has elapsed).
    strong_signal_threshold : float
        Signal value that qualifies as "strong", doubling the base position size.

    Exit / risk parameters
    ----------------------
    stop_loss_pct : float
        Hard stop — position is closed immediately if price falls this far
        below entry.
    take_profit_pct : float
        Take-profit target — position is closed when price rises this far
        above entry.
    trailing_stop_pct : float
        Once the trailing stop is activated, the stop price trails the high-
        water mark by this percentage.

    Position sizing
    ---------------
    base_position_dollars : float
        Dollar value of a standard-strength trade.
    max_position_dollars : float
        Absolute cap on any single position regardless of signal strength.

    Timing
    ------
    min_holding_period_minutes : int
        Positions cannot be exited via signal reversal before this many minutes
        have elapsed (prevents whipsaw exits immediately after entry).
    max_holding_period_minutes : int
        Positions are force-closed after this duration regardless of signal.
    market_open_buffer_minutes : int
        Minutes after the 9:30 open before trading begins (avoids opening
        auction volatility).
    market_close_buffer_minutes : int
        Minutes before the 4:00 close at which trading stops (ensures all
        positions close well before end-of-day).

    Portfolio-level risk limits
    ---------------------------
    max_daily_loss_dollars : float
        Trading halts for the day once cumulative realised loss hits this value.
    max_trades_per_day : int
        Hard cap on the total number of round-trips per calendar day.
    max_consecutive_losses : int
        Trading halts after this many back-to-back losing trades.

    Execution
    ---------
    use_market_orders : bool
        Currently always True; limit-order support is a planned enhancement.
    max_spread_bps : int
        Entry is skipped when the bid-ask spread exceeds this many basis points.
    """

    # Credentials
    api_key: str = os.getenv('APCA_API_KEY_ID', '')
    secret_key: str = os.getenv('APCA_API_SECRET_KEY', '')
    paper: bool = True

    # Signal thresholds
    buy_threshold: float = 0.10
    sell_threshold: float = 0.00
    strong_signal_threshold: float = 0.20

    # Exit / risk
    stop_loss_pct: float = 0.015
    take_profit_pct: float = 0.025
    trailing_stop_pct: float = 0.01

    # Position sizing
    base_position_dollars: float = 10000
    max_position_dollars: float = 30000

    # Timing
    min_holding_period_minutes: int = 3
    max_holding_period_minutes: int = 30
    market_open_buffer_minutes: int = 5
    market_close_buffer_minutes: int = 15

    # Portfolio-level risk limits
    max_daily_loss_dollars: float = 1000
    max_trades_per_day: int = 10
    max_consecutive_losses: int = 3

    # Execution
    use_market_orders: bool = True
    max_spread_bps: int = 20



class SignalType(Enum):
    """Categorical labels for the output of signal classification."""
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    NO_TRADE = "NO_TRADE"


@dataclass
class Position:
    """
    Represents a single open long position.

    Attributes
    ----------
    symbol : str
        Ticker symbol being held.
    quantity : int
        Number of shares currently held (may decrease if partial exits are added
        in a future version).
    entry_price : float
        Average fill price of the opening order.
    entry_time : datetime
        Wall-clock timestamp of when the position was opened.
    entry_signal : float
        Raw signal value that triggered entry (retained for post-trade analysis).
    stop_loss : float
        Absolute price at which a hard stop-loss is triggered.
    take_profit : float
        Absolute price at which the take-profit target is triggered.
    trailing_stop_active : bool
        True once price has risen ≥1 % above entry; enables the trailing stop.
    trailing_stop_price : float
        Current trailing-stop price (ratchets upward as price rises).
    max_profit : float
        Highest unrealised P&L observed during this trade's lifetime (used for
        post-trade analysis and reporting).
    current_price : float
        Most recently observed market price (updated every cycle).
    unrealized_pnl : float
        (current_price − entry_price) × quantity, updated every cycle.
    """

    symbol: str
    quantity: int
    entry_price: float
    entry_time: datetime
    entry_signal: float
    stop_loss: float
    take_profit: float
    trailing_stop_active: bool = False
    trailing_stop_price: float = 0.0
    max_profit: float = 0.0
    current_price: float = 0.0
    unrealized_pnl: float = 0.0


@dataclass
class PerformanceMetrics:
    """
    Lightweight rolling tracker for trade statistics.

    Updated via update() after every closed trade. All daily counters
    (trades_today, daily_pnl) are reset at the start of each calendar day
    inside TradingSystem.trading_cycle().

    Attributes
    ----------
    total_trades : int
        Lifetime count of completed round-trips.
    winning_trades / losing_trades : int
        Running counts of profitable and unprofitable trades.
    total_pnl : float
        Net realised P&L across all trades (lifetime).
    daily_pnl : float
        Net realised P&L since the current trading day began.
    trades_today : int
        Number of round-trips completed today.
    consecutive_losses : int
        Number of most-recent trades that were all losses. Reset to 0 on any win.
    """

    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    daily_pnl: float = 0.0
    trades_today: int = 0
    consecutive_losses: int = 0

    def update(self, trade_pnl: float):
        """
        Record the result of a completed trade.

        Parameters
        ----------
        trade_pnl : float
            Net P&L (after any commissions if tracked externally) of the trade.
        """
        self.total_trades += 1
        self.trades_today += 1
        self.total_pnl += trade_pnl
        self.daily_pnl += trade_pnl

        if trade_pnl > 0:
            self.winning_trades += 1
            self.consecutive_losses = 0
        else:
            self.losing_trades += 1
            self.consecutive_losses += 1



class SignalGenerator:
    """
    Produces a scalar trading signal in the range [−1, +1] from OHLCV bar data.

    Signal composition
    ------------------
    The combined signal blends two sub-signals:

        combined = 0.8 × mean_reversion + 0.2 × volume_momentum

    Mean-reversion component (80 %)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Measures how far the current price has deviated from a blended moving
    average (70 % × MA20 + 30 % × MA30).

        deviation     = (weighted_MA − price) / price
        mr_signal     = deviation × 40          (scaled into [−1, 1] range)

    A positive value means price is below the average, indicating a potential buy.
    A negative value means price is above the average, indicating a potential sell.

    Volume-confirmed momentum component (20 %)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Detects short-term directional momentum only when it is confirmed by above-
    average volume (volume_ratio > 1.2).

        momentum_10   = (price_now − price_10bars_ago) / price_10bars_ago
        volume_ratio  = avg_volume(5 bars) / avg_volume(20 bars)
        mom_signal    = momentum_10 × 10 × (volume_ratio − 1)

    Parameters
    ----------
    config : TradingConfig
        Shared system configuration (thresholds are read from here).
    """

    def __init__(self, config: TradingConfig):
        self.config = config

    def calculate_signal(self, bars: pd.DataFrame) -> Tuple[float, Dict]:
        """
        Compute the combined trading signal from a window of 1-minute bars.

        Parameters
        ----------
        bars : pd.DataFrame
            DataFrame with at minimum columns ['close', 'volume'].
            Must contain at least 30 rows; returns (0.0, {}) otherwise.

        Returns
        -------
        combined_signal : float
            Scalar value clipped to [−1, +1].
            Positive means bullish (mean-reversion buy or momentum buy).
            Negative means bearish (price above moving average or negative momentum).
        details : dict
            Intermediate indicator values for logging and debugging:
              ma20, ma30, current_price, deviation_pct, momentum_10 (%),
              volume_ratio, mean_reversion_signal, momentum_signal.
        """
        if len(bars) < 30:
            return 0.0, {}

        ma20 = bars['close'].tail(20).mean()
        ma30 = bars['close'].tail(30).mean()
        current_price = bars['close'].iloc[-1]

        # Blend MAs to reduce noise from a single period
        weighted_ma = 0.7 * ma20 + 0.3 * ma30
        deviation = (weighted_ma - current_price) / current_price
        mean_reversion_signal = deviation * 40   # scale: ~2 % deviation gives signal ≈ 0.80

        momentum_signal = 0
        momentum_10 = 0
        volume_ratio = 1

        if len(bars) >= 10:
            momentum_10 = (current_price - bars['close'].iloc[-10]) / bars['close'].iloc[-10]
            recent_volume = bars['volume'].tail(5).mean()
            avg_volume = bars['volume'].tail(20).mean()
            volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1

            # Only include momentum when volume surge confirms the move
            if volume_ratio > 1.2 and abs(momentum_10) > 0.001:
                momentum_signal = momentum_10 * 10 * (volume_ratio - 1)

        combined_signal = 0.8 * mean_reversion_signal + 0.2 * momentum_signal
        combined_signal = np.clip(combined_signal, -1, 1)

        details = {
            'ma20': ma20,
            'ma30': ma30,
            'current_price': current_price,
            'deviation_pct': deviation * 100,
            'momentum_10': momentum_10 * 100,
            'volume_ratio': volume_ratio,
            'mean_reversion_signal': mean_reversion_signal,
            'momentum_signal': momentum_signal
        }

        return combined_signal, details

    def classify_signal_strength(self, signal: float) -> str:
        """
        Bucket a signal value into a qualitative strength tier.

        Parameters
        ----------
        signal : float
            Raw combined signal in [−1, +1].

        Returns
        -------
        str
            One of {'strong', 'standard', 'weak'}.
            Tier affects position sizing in RiskManager.calculate_position_size().
        """
        abs_signal = abs(signal)
        if abs_signal >= self.config.strong_signal_threshold:
            return 'strong'
        elif abs_signal >= self.config.buy_threshold:
            return 'standard'
        else:
            return 'weak'



class RiskManager:
    """
    Encapsulates all position-sizing and risk-limit logic.

    Position sizing
    ---------------
    The dollar value of each new position is determined by signal strength and
    reduced proportionally when the system is under stress (consecutive losses
    or approaching the daily P&L cap):

        base  = base_position_dollars × multiplier   (×2 strong, ×1 standard, ×0.5 weak)
        after consecutive-loss haircut: ×0.5 if consecutive_losses ≥ 2
        after daily-loss haircut: ×0.5 if |daily_pnl| > 50 % of daily cap
        clamped to [1 000, max_position_dollars]

    Parameters
    ----------
    config : TradingConfig
        Shared system configuration.
    """

    def __init__(self, config: TradingConfig):
        self.config = config
        self.daily_pnl = 0.0          # mirror of PerformanceMetrics.daily_pnl
        self.consecutive_losses = 0   # mirror of PerformanceMetrics.consecutive_losses

    def calculate_position_size(self, signal_strength: str, account_value: float) -> float:
        """
        Determine how many dollars to allocate to the next trade.

        Parameters
        ----------
        signal_strength : str
            One of {'strong', 'standard', 'weak'} from SignalGenerator.
        account_value : float
            Current account equity (currently unused but available for future
            equity-based sizing).

        Returns
        -------
        float
            Dollar value to invest (not share count; caller divides by price).
        """
        # Base allocation by signal tier
        if signal_strength == 'strong':
            position_size = self.config.base_position_dollars * 2
        elif signal_strength == 'standard':
            position_size = self.config.base_position_dollars
        else:
            position_size = self.config.base_position_dollars * 0.5

        # Reduce size when on a losing streak (capital preservation)
        if self.consecutive_losses >= 2:
            position_size *= 0.5

        # Reduce size when approaching daily loss cap (risk throttling)
        if abs(self.daily_pnl) > self.config.max_daily_loss_dollars * 0.5:
            position_size *= 0.5

        # Hard ceiling and minimum floor
        position_size = min(position_size, self.config.max_position_dollars)
        position_size = max(position_size, 1000)

        return position_size

    def check_risk_limits(self, metrics: PerformanceMetrics) -> Tuple[bool, str]:
        """
        Gate trading activity against portfolio-level risk limits.

        Parameters
        ----------
        metrics : PerformanceMetrics
            Current session statistics.

        Returns
        -------
        can_trade : bool
            False if any limit is breached; True otherwise.
        reason : str
            Human-readable explanation for why trading was halted (or "OK").
        """
        if abs(metrics.daily_pnl) >= self.config.max_daily_loss_dollars:
            return False, f"Daily loss limit reached: ${metrics.daily_pnl:.2f}"

        if metrics.consecutive_losses >= self.config.max_consecutive_losses:
            return False, f"Max consecutive losses: {metrics.consecutive_losses}"

        if metrics.trades_today >= self.config.max_trades_per_day:
            return False, f"Max daily trades: {metrics.trades_today}"

        return True, "OK"

    def update_trailing_stop(self, position: Position, current_price: float):
        """
        Activate and ratchet the trailing stop for an open position.

        Activation: The trailing stop becomes active once unrealised profit
        reaches 1 % above entry. This prevents the trailing stop from
        triggering on normal short-term noise immediately after entry.

        Ratcheting: Once active, the stop is moved up (never down) each time
        current_price makes a new high, maintaining a constant percentage gap
        below the peak.

        Parameters
        ----------
        position : Position
            The currently open position (mutated in place).
        current_price : float
            Latest observed price.
        """
        profit_pct = (current_price - position.entry_price) / position.entry_price

        # Activate trailing stop on first time profit exceeds 1 %
        if profit_pct > 0.01 and not position.trailing_stop_active:
            position.trailing_stop_active = True
            position.trailing_stop_price = current_price * (1 - self.config.trailing_stop_pct)
            logger.info(f"Trailing stop activated at ${position.trailing_stop_price:.2f}")

        # Ratchet upward — never allow stop to move down
        if position.trailing_stop_active:
            new_stop = current_price * (1 - self.config.trailing_stop_pct)
            if new_stop > position.trailing_stop_price:
                position.trailing_stop_price = new_stop



class TradingSystem:
    """
    Orchestrates the full trading lifecycle for a single symbol.

    Responsibilities
    ----------------
    • Initialises Alpaca REST clients (trading + market data)
    • Runs a 60-second async event loop during market hours
    • Delegates signal generation to SignalGenerator
    • Delegates risk decisions to RiskManager
    • Manages the lifecycle of a single Position object
    • Writes trade records to CSV after each close
    • Performs an emergency shutdown (close + cancel all orders) on fatal errors

    Parameters
    ----------
    config : TradingConfig
        All tunable parameters.
    """

    def __init__(self, config: TradingConfig):
        self.config = config
        self.running = False

        # Alpaca trading client — handles order submission, account queries, etc.
        self.trading_client = TradingClient(
            api_key=config.api_key,
            secret_key=config.secret_key,
            paper=config.paper
        )

        # Alpaca market-data client — handles historical bar and quote requests
        self.data_client = StockHistoricalDataClient(
            api_key=config.api_key,
            secret_key=config.secret_key
        )

        self.signal_generator = SignalGenerator(config)
        self.risk_manager = RiskManager(config)

        # State
        self.current_position: Optional[Position] = None
        self.current_symbol: str = 'AAPL'     # symbol traded; extend to multi-symbol as needed
        self.metrics = PerformanceMetrics()
        self.trade_history = []                # list of dicts, serialised to CSV
        self.last_trade_date = None            # tracks calendar-day rollovers

        logger.info("Trading System v10.0 initialized")


    async def start(self):
        """
        Main entry point. Logs configuration then enters the trading loop.

        The loop polls _is_market_hours() every 60 seconds and delegates to
        trading_cycle() during market hours. Any unhandled exception triggers
        emergency_shutdown() before the coroutine exits.
        """
        logger.info("Starting Trading System v10.0...")
        self.running = True

        try:
            await self.log_configuration()

            while self.running:
                if self._is_market_hours():
                    await self.trading_cycle()
                await asyncio.sleep(60)

        except Exception as e:
            logger.error(f"System error: {e}")
            await self.emergency_shutdown()


    async def trading_cycle(self):
        """
        Execute one iteration of the trading loop (called every ~60 seconds).

        Steps
        -----
        1. Roll over daily counters if the calendar date has changed.
        2. Check portfolio-level risk limits; halt if any are breached.
        3. Fetch the most recent 60 minutes of 1-minute bars.
        4. Compute the combined signal and classify its strength.
        5. If no position is open, attempt entry when signal > buy_threshold.
        6. If a position is open, evaluate exit conditions.
        """
        try:
            current_date = datetime.now().date()
            if current_date != self.last_trade_date:
                self.metrics.trades_today = 0
                self.metrics.daily_pnl = 0.0
                self.risk_manager.daily_pnl = 0.0
                self.last_trade_date = current_date
                logger.info(f"New trading day: {current_date}")

            can_trade, reason = self.risk_manager.check_risk_limits(self.metrics)
            if not can_trade:
                logger.warning(f"Trading halted: {reason}")
                return

            bars = await self.get_recent_bars(self.current_symbol)
            if bars is None or len(bars) < 30:
                return

            signal, details = self.signal_generator.calculate_signal(bars)
            signal_strength = self.signal_generator.classify_signal_strength(signal)

            # Throttled logging: only log signal every 5 minutes to reduce noise
            if datetime.now().minute % 5 == 0:
                logger.info(f"Signal: {signal:.3f} ({signal_strength}) | "
                            f"Position: {self.current_position is not None}")

            current_price = bars['close'].iloc[-1]

            if self.current_position is None:
                if signal > self.config.buy_threshold:
                    await self.enter_position(signal, signal_strength, current_price)
            else:
                await self.manage_position(signal, current_price)

        except Exception as e:
            logger.error(f"Trading cycle error: {e}")


    async def enter_position(self, signal: float, signal_strength: str, current_price: float):
        """
        Size and submit a market buy order, then record the resulting position.

        The method aborts silently (with a log message) if:
          • The spread check fails (bid-ask spread > max_spread_bps).
          • The calculated position size is less than 1 share.
          • The order is not immediately filled.

        Parameters
        ----------
        signal : float
            Raw combined signal value that triggered entry.
        signal_strength : str
            Tier label {'strong', 'standard', 'weak'} for position sizing.
        current_price : float
            Latest observed close price (used for share-count calculation).
        """
        try:
            account = self.trading_client.get_account()
            account_value = float(account.equity)

            # Convert dollar allocation to share count
            position_dollars = self.risk_manager.calculate_position_size(signal_strength, account_value)
            shares = int(position_dollars / current_price)

            if shares < 1:
                logger.info("Position too small, skipping")
                return

            # Abort if spread is too wide (avoids poor fills on illiquid moments)
            if not await self.check_spread():
                return

            logger.info(f"ENTERING: {self.current_symbol} @ ${current_price:.2f} x {shares} | "
                        f"Signal: {signal:.3f} ({signal_strength})")

            # Submit market order (GTC ensures fill even if processing is slow)
            order_request = MarketOrderRequest(
                symbol=self.current_symbol,
                qty=shares,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC
            )

            order = self.trading_client.submit_order(order_request)

            # Record position only after confirmed (partial) fill
            if order and order.status in [OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED]:
                self.current_position = Position(
                    symbol=self.current_symbol,
                    quantity=int(order.filled_qty or shares),
                    entry_price=float(order.filled_avg_price or current_price),
                    entry_time=datetime.now(),
                    entry_signal=signal,
                    stop_loss=current_price * (1 - self.config.stop_loss_pct),
                    take_profit=current_price * (1 + self.config.take_profit_pct)
                )

                logger.info(f"POSITION OPENED | SL: ${self.current_position.stop_loss:.2f} | "
                            f"TP: ${self.current_position.take_profit:.2f}")

        except Exception as e:
            logger.error(f"Failed to enter position: {e}")

    async def manage_position(self, signal: float, current_price: float):
        """
        Update position state and evaluate all exit conditions each cycle.

        Exit conditions (evaluated in priority order)
        ----------------------------------------------
        1. Hard stop-loss      — price ≤ entry × (1 − stop_loss_pct)
        2. Trailing stop       — trailing stop is active and price ≤ trailing_stop_price
        3. Take-profit target  — price ≥ entry × (1 + take_profit_pct)
        4. Max holding period  — time held ≥ max_holding_period_minutes
        5. Signal reversal     — signal < sell_threshold AND held ≥ min_holding_period_minutes

        Parameters
        ----------
        signal : float
            Latest combined signal value.
        current_price : float
            Latest observed close price.
        """
        if not self.current_position:
            return

        try:
            # Update live P&L metrics on the position object
            self.current_position.current_price = current_price
            self.current_position.unrealized_pnl = (
                (current_price - self.current_position.entry_price) *
                self.current_position.quantity
            )
            self.current_position.max_profit = max(
                self.current_position.max_profit,
                self.current_position.unrealized_pnl
            )

            # Activate / ratchet trailing stop
            self.risk_manager.update_trailing_stop(self.current_position, current_price)

            holding_minutes = (datetime.now() - self.current_position.entry_time).total_seconds() / 60
            should_exit = False
            exit_reason = ""

            if current_price <= self.current_position.stop_loss:
                should_exit = True
                exit_reason = "StopLoss"
            elif (self.current_position.trailing_stop_active and
                  current_price <= self.current_position.trailing_stop_price):
                should_exit = True
                exit_reason = "TrailingStop"
            elif current_price >= self.current_position.take_profit:
                should_exit = True
                exit_reason = "TakeProfit"
            elif holding_minutes >= self.config.max_holding_period_minutes:
                should_exit = True
                exit_reason = "MaxTime"
            elif signal < self.config.sell_threshold:
                # Only exit on signal reversal after minimum hold to avoid whipsaws
                if holding_minutes >= self.config.min_holding_period_minutes:
                    should_exit = True
                    exit_reason = "SignalExit"

            if should_exit:
                await self.exit_position(exit_reason)

        except Exception as e:
            logger.error(f"Failed to manage position: {e}")

    async def exit_position(self, reason: str):
        """
        Submit a market sell order for the entire open position and record the trade.

        After a successful fill, the method:
          • Updates PerformanceMetrics and RiskManager counters.
          • Logs the realised P&L and exit reason.
          • Calls record_trade() to append to the CSV log.
          • Clears current_position.

        Parameters
        ----------
        reason : str
            Human-readable label for the exit trigger (e.g. "StopLoss",
            "TakeProfit", "SignalExit"). Written to the trade log.
        """
        if not self.current_position:
            return

        try:
            logger.info(f"EXITING: {self.current_position.symbol} | Reason: {reason}")

            order_request = MarketOrderRequest(
                symbol=self.current_position.symbol,
                qty=self.current_position.quantity,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC
            )

            order = self.trading_client.submit_order(order_request)

            if order:
                exit_price = float(order.filled_avg_price or self.current_position.current_price)
                pnl = (exit_price - self.current_position.entry_price) * self.current_position.quantity
                pnl_pct = pnl / (self.current_position.entry_price * self.current_position.quantity) * 100

                # Propagate result to metrics and risk manager
                self.metrics.update(pnl)
                self.risk_manager.consecutive_losses = self.metrics.consecutive_losses

                logger.info(f"CLOSED: ${pnl:.2f} ({pnl_pct:.2f}%) | {reason}")

                self.record_trade(self.current_position, exit_price, pnl, reason)
                self.current_position = None

        except Exception as e:
            logger.error(f"Failed to exit position: {e}")


    async def get_recent_bars(self, symbol: str, periods: int = 60) -> Optional[pd.DataFrame]:
        """
        Fetch the most recent `periods` minutes of 1-minute OHLCV bars via
        the Alpaca historical data API.

        Parameters
        ----------
        symbol : str
            Ticker symbol to fetch.
        periods : int
            How many minutes of history to request (default 60).

        Returns
        -------
        pd.DataFrame or None
            DataFrame indexed by timestamp with columns open/high/low/close/volume.
            Returns None on API error or if the symbol is missing from the response.
        """
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=datetime.now() - timedelta(minutes=periods)
            )

            bars_data = self.data_client.get_stock_bars(request)
            if symbol in bars_data.df.index.get_level_values(0):
                return bars_data.df.loc[symbol]
            return None

        except Exception as e:
            logger.error(f"Failed to get bars for {symbol}: {e}")
            return None

    async def check_spread(self) -> bool:
        """
        Verify the current bid-ask spread is within the configured limit.

        An excessively wide spread (> max_spread_bps) means the market is
        illiquid at this moment and a market order would incur large implicit
        transaction costs.

        Returns
        -------
        bool
            True if the spread is acceptable (or if the quote fetch fails, to
            avoid blocking trades on transient API errors).
        """
        try:
            quote_request = StockLatestQuoteRequest(symbol_or_symbols=self.current_symbol)
            quote = self.data_client.get_stock_latest_quote(quote_request)[self.current_symbol]

            if quote.ask_price > 0 and quote.bid_price > 0:
                spread_bps = (quote.ask_price - quote.bid_price) / quote.bid_price * 10000
                if spread_bps > self.config.max_spread_bps:
                    logger.warning(f"Spread too wide: {spread_bps:.1f} bps")
                    return False

            return True

        except Exception as e:
            logger.error(f"Failed to check spread: {e}")
            return True   # fail-open: don't block trading on a transient API error


    def record_trade(self, position: Position, exit_price: float, pnl: float, reason: str):
        """
        Append a completed trade to the in-memory list and flush to CSV.

        The CSV file (trades_v10.csv) accumulates across the session so that
        post-session analysis can be performed without reading logs.

        Parameters
        ----------
        position : Position
            The position that was just closed (still has full entry metadata).
        exit_price : float
            Actual average fill price of the closing order.
        pnl : float
            Net realised P&L of the trade in dollars.
        reason : str
            Exit trigger label.
        """
        trade_record = {
            'timestamp': datetime.now(),
            'symbol': position.symbol,
            'entry_price': position.entry_price,
            'exit_price': exit_price,
            'quantity': position.quantity,
            'pnl': pnl,
            'pnl_pct': (exit_price - position.entry_price) / position.entry_price * 100,
            'holding_minutes': (datetime.now() - position.entry_time).total_seconds() / 60,
            'entry_signal': position.entry_signal,
            'exit_reason': reason,
            'max_profit': position.max_profit
        }

        self.trade_history.append(trade_record)

        try:
            df = pd.DataFrame(self.trade_history)
            df.to_csv('trades_v10.csv', index=False)
        except Exception:
            pass   # non-critical — do not crash the trading loop on a disk error


    async def log_configuration(self):
        """
        Log the full system configuration and current account state at startup.

        Useful for verifying settings before the first trade and for
        reconstructing the exact configuration used in a past session.
        """
        account = self.trading_client.get_account()

        logger.info("=" * 60)
        logger.info("TRADING SYSTEM v10.0 - CONFIGURATION")
        logger.info("=" * 60)
        logger.info(f"Account Equity: ${account.equity}")
        logger.info(f"Buying Power: ${account.buying_power}")
        logger.info(f"Buy Threshold: {self.config.buy_threshold}")
        logger.info(f"Position Size: ${self.config.base_position_dollars}")
        logger.info(f"Stop Loss: {self.config.stop_loss_pct:.1%}")
        logger.info(f"Take Profit: {self.config.take_profit_pct:.1%}")
        logger.info(f"Max Holding: {self.config.max_holding_period_minutes} minutes")
        logger.info("=" * 60)

    async def emergency_shutdown(self):
        """
        Safely terminate all activity in the event of a fatal error.

        Steps
        -----
        1. Close the open position (if any) with reason "EmergencyShutdown".
        2. Cancel all open orders on the account (belt-and-suspenders).
        3. Set self.running = False to stop the event loop.
        """
        logger.warning("EMERGENCY SHUTDOWN")

        if self.current_position:
            await self.exit_position("EmergencyShutdown")

        try:
            self.trading_client.cancel_orders()
        except Exception:
            pass

        self.running = False
        logger.info("System shut down")


    def _is_market_hours(self) -> bool:
        """
        Return True if the current local time falls within the configured
        trading window.

        Trading window
        --------------
          Start : NYSE open (09:30) + market_open_buffer_minutes
          End   : NYSE close (16:00) − market_close_buffer_minutes
          Days  : Monday–Friday only (weekday < 5)

        Note: This implementation uses local system time. For robustness in
        production, consider using the Alpaca /v2/clock endpoint which accounts
        for market holidays and early-close days.

        Returns
        -------
        bool
        """
        now = datetime.now()

        # Skip weekends
        if now.weekday() >= 5:
            return False

        market_open = now.replace(hour=9, minute=30, second=0)
        market_close = now.replace(hour=16, minute=0, second=0)

        trading_start = market_open + timedelta(minutes=self.config.market_open_buffer_minutes)
        trading_end = market_close - timedelta(minutes=self.config.market_close_buffer_minutes)

        return trading_start <= now <= trading_end



async def main():
    """
    Validate credentials, instantiate the TradingSystem, and run it.

    Handles keyboard interrupts (Ctrl-C) gracefully by triggering
    emergency_shutdown() before exiting.
    """
    config = TradingConfig()

    if not config.api_key or not config.secret_key:
        logger.error("Please set APCA_API_KEY_ID and APCA_API_SECRET_KEY")
        return

    system = TradingSystem(config)

    try:
        await system.start()
    except KeyboardInterrupt:
        logger.info("Shutdown requested")
        await system.emergency_shutdown()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        await system.emergency_shutdown()


if __name__ == "__main__":
    asyncio.run(main())