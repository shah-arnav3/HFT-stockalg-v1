"""
Optimised Intraday Trading Backtest Engine
An event-driven, bar-by-bar backtesting framework for multi-strategy intraday
equity trading. Designed to simulate the live trading system
as closely as possible without an active brokerage connection.

Signal / entry strategies (four types)
---------------------------------------
  MA_TREND   — fast MA > slow MA, positive momentum, moderate RSI, volume > 1.15×
  MOMENTUM   — strong short-term momentum with volume surge > 1.30×
  BREAKOUT   — price in top 8 % of 20-bar range with volume and uptrend
  MEAN_REV   — price in bottom 20 % of range with RSI < 28 and reversal candle

Risk management features
------------------------
  • ATR-based stop-loss, take-profit, and trailing stop
  • Dynamic stop tightening as profit grows (see _get_dynamic_stop)
  • Two-stage partial profit-taking (40 % at 2.5 ATR, 30 % at 4.0 ATR)
  • Volatility filter (skip if ATR% outside [0.15 %, 3.5 %])
  • RSI filter (skip extremes)
  • Cooldown period between signals (min_bars_between_signals)
  • Daily loss cap, max-trades cap, and consecutive-loss cap

Outputs
-------
  • Per-symbol and combined performance metrics (return, Sharpe, drawdown …)
  • optimised_backtest_v3.png — 6-panel matplotlib report

Dependencies
------------
  numpy, pandas, matplotlib

Usage
-----
  python backtest_v3.py
"""

import numpy as np
import pandas as pd
from datetime import datetime, time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field, asdict
import logging
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)



@dataclass
class OptimizedConfig:
    """
    Single source of truth for every tunable parameter in the backtest.

    Percentages are floats (0.008 = 0.8 %). Dollar values are in USD.
    ATR multiples are dimensionless (e.g. stop_loss_atr = 2.0 means
    stop is placed 2 × ATR below entry).

    Attributes — Data
    -----------------
    start_date / end_date : str  ISO date strings "YYYY-MM-DD"
    symbols : List[str]          Tickers to backtest

    Attributes — Account / Execution
    ---------------------------------
    initial_capital : float      Starting portfolio value
    commission_per_share : float Per-share commission (both legs)
    min_commission : float       Minimum per-order commission
    slippage_bps : float         One-way slippage in basis points (2 bps default)

    Attributes — Indicators
    ------------------------
    fast_ma_period / slow_ma_period : int  MA crossover lookback windows
    momentum_period : int                  Long-momentum lookback (bars)
    short_momentum_period : int            Short-momentum lookback (bars)
    breakout_period : int                  Range high/low lookback (bars)
    atr_period / rsi_period : int          ATR and RSI lookback windows

    Attributes — Entry Filters
    --------------------------
    min_momentum_pct : float     Minimum long momentum for MA_TREND signal
    min_short_momentum_pct : float  Minimum short momentum for MOMENTUM signal
    volume_confirmation : float  Volume ratio required for MA_TREND entry
    volume_surge : float         Volume ratio required for MOMENTUM/BREAKOUT entry
    breakout_threshold : float   Price-position cutoff for BREAKOUT (0–1 scale)
    mean_rev_threshold : float   Price-position cutoff for MEAN_REV (0–1 scale)

    Attributes — ATR-Based Risk
    ----------------------------
    stop_loss_atr : float        Stop distance in ATR multiples
    take_profit_atr : float      Take-profit distance in ATR multiples
    trailing_stop_atr : float    Trailing stop gap in ATR multiples
    trailing_activation_atr : float  Profit in ATR multiples needed to activate
                                     trailing stop

    Attributes — Partial Exits
    --------------------------
    use_partial_exits : bool     Enable staged profit-taking
    partial_exit_pct : float     Fraction of position closed at first target
    first_target_atr : float     First partial exit at this many ATR of profit
    second_partial_pct : float   Fraction of position closed at second target
    second_target_atr : float    Second partial exit at this many ATR of profit

    Attributes — Position Sizing
    ----------------------------
    risk_per_trade_pct : float   Max portfolio risk per trade (Kelly-inspired)
    max_position_pct : float     Hard cap on position as % of capital
    position_size_by_volatility : bool  Scale down in high-ATR environments
    target_volatility : float    Target ATR% for volatility normalisation

    Attributes — Timing
    -------------------
    min_holding_period_minutes : int   Minimum time before signal-based exit
    max_holding_period_minutes : int   Force-close after this duration
    market_open_buffer_minutes : int   Skip bars near open (auction noise)
    market_close_buffer_minutes : int  Close any position before market close
    min_bars_between_signals : int     Cooldown after an entry signal fires

    Attributes — Daily Risk Limits
    -------------------------------
    max_daily_loss_pct : float    Daily loss cap as fraction of capital
    max_trades_per_day : int      Max round-trips per calendar day
    max_consecutive_losses : int  Halt trading after this many back-to-back losses

    Attributes — Exit Conditions
    ----------------------------
    momentum_exit_threshold : float  Short-momentum level that triggers reversal exit
    require_both_momentum : bool     Require both short and long momentum to be
                                     negative before triggering StrongReversal exit
    profit_context_exit : bool       Only exit on reversal if P&L qualifies
    min_profit_for_momentum_exit : float  Profit threshold for momentum reversal exit

    Attributes — Filters
    --------------------
    use_volatility_filter : bool   Gate trades on ATR%
    min_atr_pct / max_atr_pct : float  ATR% bounds for the volatility filter

    use_rsi_filter : bool          Gate trades on RSI extremes
    rsi_oversold / rsi_overbought : float  RSI thresholds for filter

    use_spread_filter : bool       Gate trades on simulated spread
    max_spread_pct : float         Max bid-ask spread as a fraction of price
    """

    # Data settings
    start_date: str = "2024-01-01"
    end_date: str = "2024-03-31"
    symbols: List[str] = field(default_factory=lambda: ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'TSLA'])

    # Account / execution
    initial_capital: float = 100000.0
    commission_per_share: float = 0.005
    min_commission: float = 1.0
    slippage_bps: float = 2.0

    # Indicator periods
    fast_ma_period: int = 8
    slow_ma_period: int = 21
    momentum_period: int = 10
    short_momentum_period: int = 5
    breakout_period: int = 20
    atr_period: int = 14
    rsi_period: int = 14

    # Entry thresholds
    min_momentum_pct: float = 0.0015
    min_short_momentum_pct: float = 0.004
    volume_confirmation: float = 1.15
    volume_surge: float = 1.3
    breakout_threshold: float = 0.92
    mean_rev_threshold: float = 0.20

    # ATR-based risk
    stop_loss_atr: float = 2.0
    take_profit_atr: float = 6.0
    trailing_stop_atr: float = 2.5
    trailing_activation_atr: float = 3.0

    # Partial exits
    use_partial_exits: bool = True
    partial_exit_pct: float = 0.4
    first_target_atr: float = 2.5
    second_partial_pct: float = 0.3
    second_target_atr: float = 4.0

    # Position sizing
    risk_per_trade_pct: float = 0.008
    max_position_pct: float = 0.20
    position_size_by_volatility: bool = True
    target_volatility: float = 0.01

    # Timing
    min_holding_period_minutes: int = 8
    max_holding_period_minutes: int = 150
    market_open_buffer_minutes: int = 30
    market_close_buffer_minutes: int = 25
    min_bars_between_signals: int = 8

    # Daily risk limits
    max_daily_loss_pct: float = 0.015
    max_trades_per_day: int = 6
    max_consecutive_losses: int = 2

    # Exit conditions
    momentum_exit_threshold: float = -0.01
    require_both_momentum: bool = True
    profit_context_exit: bool = True
    min_profit_for_momentum_exit: float = 0.02

    # Filters
    use_volatility_filter: bool = True
    min_atr_pct: float = 0.0015
    max_atr_pct: float = 0.035

    use_rsi_filter: bool = True
    rsi_oversold: float = 28
    rsi_overbought: float = 72

    use_spread_filter: bool = True
    max_spread_pct: float = 0.0008



@dataclass
class Position:
    """
    Represents a single open long position during the backtest simulation.

    Attributes
    ----------
    symbol : str
        Ticker being traded.
    entry_time : datetime
        Bar timestamp when the position was opened.
    entry_price : float
        Simulated fill price including slippage (entry_price × (1 + slippage)).
    quantity : int
        Current number of shares held. Decreases as partial exits fire.
    original_quantity : int
        Shares at open — used for P&L accounting of partial exits.
    direction : str
        "long" (short selling is not implemented).
    entry_signal : str
        Label of the strategy that triggered entry (MA_TREND, MOMENTUM, etc.).
    stop_loss : float
        Dynamic stop price (updated by _get_dynamic_stop as profit grows).
    take_profit : float
        Full-exit target price.
    first_target / second_target : float
        Prices at which partial exits (40 %, 30 %) are triggered.
    trailing_stop_active : bool
        True once profit exceeds trailing_activation_atr × ATR.
    trailing_stop_price : float
        Current trailing stop level (ratchets upward, never down).
    highest_price / lowest_price : float
        Intra-trade high/low for max-profit / max-loss calculation.
    entry_atr : float
        ATR at the time of entry; used consistently throughout the trade for
        all ATR-denominated calculations.
    entry_rsi : float
        RSI at entry; stored for post-trade analysis.
    commission : float
        Entry-leg commission cost.
    partial_1_done / partial_2_done : bool
        Flags to prevent double-firing of partial exit logic.
    bars_since_entry : int
        Count of 1-minute bars elapsed since entry; used by _get_dynamic_stop
        to tighten stops on stagnant trades.
    """

    symbol: str
    entry_time: datetime
    entry_price: float
    quantity: int
    original_quantity: int
    direction: str
    entry_signal: str
    stop_loss: float
    take_profit: float
    first_target: float
    second_target: float
    trailing_stop_active: bool = False
    trailing_stop_price: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = float('inf')
    entry_atr: float = 0.0
    entry_rsi: float = 50.0
    commission: float = 0.0
    partial_1_done: bool = False
    partial_2_done: bool = False
    bars_since_entry: int = 0


@dataclass
class Trade:
    """
    Immutable record of a completed (closed) trade. Stored in engine.trades
    and later serialised to a DataFrame for analysis.

    Attributes
    ----------
    symbol : str
    entry_time / exit_time : datetime
    direction : str            "long"
    entry_price / exit_price : float   Average fill prices (with slippage)
    quantity : int             Original shares opened
    pnl : float                Net P&L after all commissions
    pnl_pct : float            P&L as a percentage of capital deployed
    commission : float         Total commissions across all legs
    holding_minutes : float    Duration of the trade
    entry_signal : str         Which strategy triggered entry
    exit_reason : str          Which condition triggered exit
    max_profit : float         Peak unrealised profit during the trade
    max_loss : float           Peak unrealised loss during the trade
    partial_exits : int        Number of partial exits executed (0, 1, or 2)
    entry_rsi : float          RSI at time of entry
    """

    symbol: str
    entry_time: datetime
    exit_time: datetime
    direction: str
    entry_price: float
    exit_price: float
    quantity: int
    pnl: float
    pnl_pct: float
    commission: float
    holding_minutes: float
    entry_signal: str
    exit_reason: str
    max_profit: float
    max_loss: float
    partial_exits: int
    entry_rsi: float



class OptimizedSignalGenerator:
    """
    Computes technical indicators from OHLCV bar data and evaluates four
    entry strategies and one exit strategy.

    Design principles
    -----------------
    • All indicator calculations are defensive — wrapped in try/except and
      return an empty dict on failure, causing the engine to skip that bar.
    • Filters are applied before strategy logic to avoid wasted computation.
    • A cooldown counter (bars_since_last_signal) prevents consecutive signals
      from the same instrument in a choppy market.
    • signal_stats tracks how many signals each strategy generates for
      post-run diagnostic reporting.

    Parameters
    ----------
    config : OptimizedConfig
    """

    def __init__(self, config: OptimizedConfig):
        self.config = config
        self.bars_since_last_signal = 999     # start ready to fire immediately
        self.signal_stats = {
            'attempts': 0,
            'filtered_out': 0,
            'ma_trend': 0,
            'momentum': 0,
            'breakout': 0,
            'mean_rev': 0
        }

    def calculate_indicators(self, bars: pd.DataFrame) -> Dict:
        """
        Compute all technical indicators needed by the four entry strategies.

        Requires at least 50 bars; returns {} if the window is too short.

        Computed indicators
        -------------------
        current_price, high, low : float
            Most recent bar values.

        fast_ma, slow_ma : float
            Simple moving averages over fast_ma_period and slow_ma_period bars.
        trend : str
            "up" if fast_ma > slow_ma, "down" otherwise.
        ma_separation : float
            (fast_ma − slow_ma) / slow_ma — normalised MA gap.

        momentum : float
            (price_now − price_N_bars_ago) / price_N_bars_ago
            where N = momentum_period.
        short_momentum : float
            Same calculation over short_momentum_period.
        ultra_short_momentum : float
            One-bar return — used as a "reversal candle" filter for MEAN_REV.

        volume_ratio : float
            Latest bar volume / 20-bar median volume.
        volume_trend : float
            5-bar mean volume / 20-bar median volume.
        volume_increasing : bool
            True if volume_trend > 1.

        high_n, low_n : float
            Highest high / lowest low over the past breakout_period bars.
        price_position : float
            (price − low_n) / (high_n − low_n), in [0, 1].
            0 = at range bottom; 1 = at range top.

        atr : float
            Average True Range over atr_period bars.
        atr_pct : float
            atr / current_price.

        rsi : float
            Relative Strength Index over rsi_period bars.

        spread_pct : float
            Simulated bid-ask spread (random uniform, bounded).

        momentum_quality : float
            |momentum| × volume_ratio — composite filter for MOMENTUM signal.

        Parameters
        ----------
        bars : pd.DataFrame
            Must have columns: open, high, low, close, volume.

        Returns
        -------
        dict
            Indicator name mapped to float/str/bool value. Empty dict on failure.
        """
        if len(bars) < 50:
            return {}

        indicators = {}

        try:
            indicators['current_price'] = bars['close'].iloc[-1]
            indicators['high'] = bars['high'].iloc[-1]
            indicators['low'] = bars['low'].iloc[-1]

            indicators['fast_ma'] = bars['close'].tail(self.config.fast_ma_period).mean()
            indicators['slow_ma'] = bars['close'].tail(self.config.slow_ma_period).mean()
            indicators['trend'] = 'up' if indicators['fast_ma'] > indicators['slow_ma'] else 'down'
            indicators['ma_separation'] = (indicators['fast_ma'] - indicators['slow_ma']) / indicators['slow_ma']

            if len(bars) >= self.config.momentum_period:
                old_price = bars['close'].iloc[-self.config.momentum_period]
                indicators['momentum'] = (indicators['current_price'] - old_price) / old_price
            else:
                indicators['momentum'] = 0

            if len(bars) >= self.config.short_momentum_period:
                short_old = bars['close'].iloc[-self.config.short_momentum_period]
                indicators['short_momentum'] = (indicators['current_price'] - short_old) / short_old
            else:
                indicators['short_momentum'] = 0

            if len(bars) >= 2:
                indicators['ultra_short_momentum'] = (
                    (indicators['current_price'] - bars['close'].iloc[-2]) / bars['close'].iloc[-2]
                )
            else:
                indicators['ultra_short_momentum'] = 0

            current_volume = bars['volume'].iloc[-1]
            avg_volume_20 = bars['volume'].tail(20).median()
            avg_volume_5 = bars['volume'].tail(5).mean()

            indicators['volume_ratio'] = current_volume / avg_volume_20 if avg_volume_20 > 0 else 1.0
            indicators['volume_trend'] = avg_volume_5 / avg_volume_20 if avg_volume_20 > 0 else 1.0
            indicators['volume_increasing'] = indicators['volume_trend'] > 1.0

            indicators['high_n'] = bars['high'].tail(self.config.breakout_period).max()
            indicators['low_n'] = bars['low'].tail(self.config.breakout_period).min()

            if indicators['high_n'] > indicators['low_n']:
                indicators['price_position'] = (
                    (indicators['current_price'] - indicators['low_n']) /
                    (indicators['high_n'] - indicators['low_n'])
                )
            else:
                indicators['price_position'] = 0.5

            tr_list = []
            for i in range(1, min(self.config.atr_period + 1, len(bars))):
                h = bars['high'].iloc[-i]
                l = bars['low'].iloc[-i]
                c_prev = bars['close'].iloc[-i - 1] if i < len(bars) - 1 else bars['close'].iloc[-i]
                # True Range = max of: H-L, |H-prev_close|, |L-prev_close|
                tr = max(h - l, abs(h - c_prev), abs(l - c_prev))
                tr_list.append(tr)

            indicators['atr'] = np.mean(tr_list) if tr_list else 0.01
            indicators['atr_pct'] = indicators['atr'] / indicators['current_price']

            changes = bars['close'].diff()
            gains = changes.where(changes > 0, 0).tail(self.config.rsi_period)
            losses = -changes.where(changes < 0, 0).tail(self.config.rsi_period)

            avg_gain = gains.mean()
            avg_loss = losses.mean()

            if avg_loss != 0:
                rs = avg_gain / avg_loss
                indicators['rsi'] = 100 - (100 / (1 + rs))
            else:
                indicators['rsi'] = 100 if avg_gain > 0 else 50

            # Simulated spread (uniform random within realistic intraday bounds)
            indicators['spread_pct'] = np.random.uniform(0.0005, 0.0015)

            # Composite signal quality score
            indicators['momentum_quality'] = abs(indicators['momentum']) * indicators['volume_ratio']

        except Exception as e:
            logger.error(f"Indicator calculation error: {e}")
            return {}

        return indicators

    def check_filters(self, indicators: Dict) -> Tuple[bool, str]:
        """
        Apply pre-signal filters that gate ALL entry strategies.

        Filters checked (all must pass)
        --------------------------------
        1. Volatility filter — ATR% must be within [min_atr_pct, max_atr_pct].
           Avoids taking trades when the market is either too flat (no edge)
           or too volatile (stop gets hit on noise).
        2. RSI extremes — Block entry when RSI is in the outermost 10 % of its
           range (overbought + 10 or oversold − 10). MEAN_REV has its own
           tighter RSI check inside generate_entry_signal().
        3. Spread filter — Skip if simulated spread exceeds max_spread_pct.
        4. Cooldown — Require at least min_bars_between_signals bars since the
           last signal to prevent rapid-fire entries in a trending market.

        Parameters
        ----------
        indicators : Dict
            Output of calculate_indicators().

        Returns
        -------
        passed : bool
        reason : str
            Reason string is empty when passed=True, otherwise names the filter
            that rejected the bar (for signal_stats accounting).
        """
        if self.config.use_volatility_filter:
            atr_pct = indicators.get('atr_pct', 0)
            if atr_pct < self.config.min_atr_pct:
                return False, 'low_volatility'
            if atr_pct > self.config.max_atr_pct:
                return False, 'high_volatility'

        if self.config.use_rsi_filter:
            rsi = indicators.get('rsi', 50)
            if rsi > self.config.rsi_overbought + 10:
                return False, 'rsi_extreme_high'
            if rsi < self.config.rsi_oversold - 10:
                return False, 'rsi_extreme_low'

        if self.config.use_spread_filter:
            if indicators.get('spread_pct', 1) > self.config.max_spread_pct:
                return False, 'spread_too_wide'

        if self.bars_since_last_signal < self.config.min_bars_between_signals:
            return False, 'too_soon'

        return True, 'passed'

    def generate_entry_signal(self, indicators: Dict, bars: pd.DataFrame = None) -> Tuple[str, str]:
        """
        Evaluate the four entry strategies and return the first one that fires.

        Strategies are evaluated in order of priority:
          MA_TREND > MOMENTUM > BREAKOUT > MEAN_REV

        Strategy logic
        --------------
        MA_TREND
          Captures established trends:
          • fast MA > slow MA  (trend is up)
          • long momentum > min_momentum_pct  (price moving in trend direction)
          • volume_ratio > volume_confirmation  (above-average participation)
          • 40 < RSI < 65  (not overbought, not deeply oversold)
          • ma_separation > 0.001  (MAs are meaningfully apart, not just crossing)

        MOMENTUM
          Captures short-term burst moves:
          • short_momentum > min_short_momentum_pct  (strong 5-bar push)
          • volume_ratio > volume_surge  (high-conviction volume behind move)
          • long momentum also positive  (confirms direction)
          • RSI < 70  (not overbought)
          • momentum_quality > 0.004  (combined quality threshold)

        BREAKOUT
          Captures range expansions:
          • price_position > breakout_threshold  (near 20-bar high)
          • long momentum > min_momentum_pct  (still moving up)
          • volume_ratio > volume_surge  (volume confirms breakout)
          • trend == 'up'  (MA structure agrees)

        MEAN_REV
          Captures oversold bounces:
          • price_position < mean_rev_threshold  (near 20-bar low)
          • RSI < rsi_oversold  (deeply oversold)
          • short_momentum > −0.003  (selling pressure easing)
          • ultra_short_momentum > 0  (most recent bar is green — reversal candle)

        Parameters
        ----------
        indicators : Dict
            Output of calculate_indicators().
        bars : pd.DataFrame
            Raw bars (unused here; reserved for future pattern-based strategies).

        Returns
        -------
        signal_type : str or None
            Strategy label, or None if no signal fires.
        direction : str or None
            Always "long" when a signal fires; None otherwise.
        """
        if not indicators:
            return None, None

        self.signal_stats['attempts'] += 1
        self.bars_since_last_signal += 1

        # Run pre-signal filters first
        filters_pass, filter_reason = self.check_filters(indicators)
        if not filters_pass:
            self.signal_stats['filtered_out'] += 1
            return None, None

        # Extract commonly used indicator values for readability
        momentum = indicators.get('momentum', 0)
        short_momentum = indicators.get('short_momentum', 0)
        volume_ratio = indicators.get('volume_ratio', 1)
        trend = indicators.get('trend', 'neutral')
        price_position = indicators.get('price_position', 0.5)
        rsi = indicators.get('rsi', 50)
        momentum_quality = indicators.get('momentum_quality', 0)

        if (trend == 'up' and
                momentum > self.config.min_momentum_pct and
                volume_ratio > self.config.volume_confirmation and
                40 < rsi < 65 and
                indicators.get('ma_separation', 0) > 0.001):
            self.signal_stats['ma_trend'] += 1
            self.bars_since_last_signal = 0
            return 'MA_TREND', 'long'

        if (short_momentum > self.config.min_short_momentum_pct and
                volume_ratio > self.config.volume_surge and
                momentum > 0 and
                rsi < 70 and
                momentum_quality > 0.004):
            self.signal_stats['momentum'] += 1
            self.bars_since_last_signal = 0
            return 'MOMENTUM', 'long'

        if (price_position > self.config.breakout_threshold and
                momentum > self.config.min_momentum_pct and
                volume_ratio > self.config.volume_surge and
                trend == 'up'):
            self.signal_stats['breakout'] += 1
            self.bars_since_last_signal = 0
            return 'BREAKOUT', 'long'

        if (price_position < self.config.mean_rev_threshold and
                rsi < self.config.rsi_oversold and
                short_momentum > -0.003 and
                indicators.get('ultra_short_momentum', 0) > 0):
            self.signal_stats['mean_rev'] += 1
            self.bars_since_last_signal = 0
            return 'MEAN_REV', 'long'

        return None, None

    def should_exit(self, position: Position, indicators: Dict,
                    current_price: float, holding_minutes: float) -> Tuple[bool, str]:
        """
        Evaluate signal-based exit conditions for an open position.

        Note: Hard exits (stop-loss, take-profit, trailing stop, end-of-day)
        are handled directly in run_backtest(). This method handles the
        softer "market-signal-has-changed" exits.

        Conditions checked
        ------------------
        1. StrongReversal
           Both short_momentum and long momentum flip negative (> thresholds),
           AND either the position is modestly losing OR has hit the minimum
           profit target. The require_both_momentum flag prevents premature
           exits on one-leg pullbacks.

        2. TrendReversalLoss / TrendReversalProfit
           MA crossover flips to "down" while in a long position.
           At a loss (< −1 %), exit to limit damage.
           At a profit (> 3 %), exit to protect gains.

        3. MaxTime
           Force-close after max_holding_period_minutes regardless of P&L.

        4. ExtremeOverbought
           RSI > 85 with at least 1.5 % unrealised profit — take the gift.

        5. EmergencyStop
           P&L dropped below −4 % — something went wrong, exit immediately.

        Parameters
        ----------
        position : Position
        indicators : Dict
        current_price : float
        holding_minutes : float

        Returns
        -------
        should_exit : bool
        exit_reason : str  (empty string if should_exit is False)
        """
        # Never exit during the minimum holding period (prevents whipsaw exits)
        if holding_minutes < self.config.min_holding_period_minutes:
            return False, ''

        pnl_pct = (current_price - position.entry_price) / position.entry_price

        if self.config.require_both_momentum:
            if (indicators.get('short_momentum', 0) < self.config.momentum_exit_threshold and
                    indicators.get('momentum', 0) < -0.002):
                if pnl_pct < -0.005 or pnl_pct > self.config.min_profit_for_momentum_exit:
                    return True, 'StrongReversal'

        if position.direction == 'long' and indicators.get('trend') == 'down':
            if pnl_pct < -0.01:
                return True, 'TrendReversalLoss'
            if pnl_pct > 0.03:
                return True, 'TrendReversalProfit'

        if holding_minutes >= self.config.max_holding_period_minutes:
            return True, 'MaxTime'

        rsi = indicators.get('rsi', 50)
        if rsi > 85 and pnl_pct > 0.015:
            return True, 'ExtremeOverbought'

        if pnl_pct < -0.04:
            return True, 'EmergencyStop'

        return False, ''



class OptimizedBacktestEngine:
    """
    Bar-by-bar simulation engine. Processes every 1-minute bar in sequence,
    maintaining a single Position object and accumulating Trade records.

    Cost model
    ----------
    • Slippage: applied at entry (×(1 + slippage_bps/10000)) and at exit
      (×(1 − slippage_bps/10000)).
    • Commission: max(shares × commission_per_share, min_commission) per leg,
      plus additional legs for partial exits.
    • Capital accounting: current_capital is debited at entry and credited
      at exit (including partial exits). The equity_curve records total
      portfolio value (capital + unrealised P&L) after each bar.

    Parameters
    ----------
    config : OptimizedConfig
    """

    def __init__(self, config: OptimizedConfig):
        self.config = config
        self.signal_generator = OptimizedSignalGenerator(config)
        self.reset()

    def reset(self):
        """Reset all mutable state so the engine can be reused across symbols."""
        self.current_capital = self.config.initial_capital
        self.position: Optional[Position] = None
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.consecutive_losses = 0
        self.last_trade_date = None
        self.trades: List[Trade] = []
        self.equity_curve = []
        self.all_signals = []
        self.partial_exits_count = 0

    def calculate_position_size(self, price: float, atr: float) -> int:
        """
        Determine share count using ATR-based risk sizing.

        Method
        ------
        1. Risk amount = current_capital × risk_per_trade_pct
        2. Stop distance = atr × stop_loss_atr
        3. Base shares = risk_amount / stop_distance  ("1R" position)
        4. Volatility adjustment (optional): if ATR% > target_volatility,
           scale down proportionally to normalise risk across instruments.
        5. Cap at max_position_pct × capital / price.
        6. Return 0 if the resulting dollar value is below $1 000 (minimum
           viable trade size).

        Parameters
        ----------
        price : float   Current bar price
        atr : float     Current ATR value

        Returns
        -------
        int   Number of shares, or 0 if the position would be too small.
        """
        risk_amount = self.current_capital * self.config.risk_per_trade_pct
        stop_distance = atr * self.config.stop_loss_atr
        base_shares = int(risk_amount / stop_distance)

        if self.config.position_size_by_volatility:
            atr_pct = atr / price
            if atr_pct > self.config.target_volatility:
                # Scale down when volatility is above target (normalise risk)
                vol_multiplier = max(0.5, min(1.0, self.config.target_volatility / atr_pct))
            else:
                vol_multiplier = 1.0
            adjusted_shares = int(base_shares * vol_multiplier)
        else:
            adjusted_shares = base_shares

        # Hard dollar cap
        max_shares = int((self.current_capital * self.config.max_position_pct) / price)
        final_shares = min(adjusted_shares, max_shares)

        # Minimum viable size check
        if final_shares * price < 1000:
            return 0

        return final_shares

    def run_backtest(self, data: pd.DataFrame, symbol: str) -> Dict:
        """
        Simulate trading over the full historical dataset.

        For each bar (starting at index 60 to ensure sufficient indicator
        history), the engine:

          1. Rolls over daily counters on calendar-date change.
          2. Skips bars outside the trading window (open buffer / close buffer).
          3. Computes indicators on a 60-bar rolling window.
          4. Stores a signal snapshot to all_signals (for analysis).
          5. If flat: checks risk limits and attempts entry.
          6. If long: checks stop-loss, partial exits, take-profit, trailing
             stop, and signal-based exits in that order.
          7. Appends a portfolio equity value to equity_curve.

        Parameters
        ----------
        data : pd.DataFrame
            1-minute OHLCV bars indexed by timestamp.
        symbol : str
            Used for logging and trade records.

        Returns
        -------
        dict with keys:
          'trades'       — List[Trade]
          'signals'      — pd.DataFrame of all indicator snapshots
          'equity_curve' — pd.Series of portfolio value over time
        """
        logger.info(f"Backtesting {symbol} with {len(data)} bars")

        for i in range(60, len(data)):
            current_time = data.index[i]
            current_date = current_time.date()

            # Daily rollover
            if current_date != self.last_trade_date:
                self.daily_trades = 0
                self.daily_pnl = 0.0
                self.last_trade_date = current_date

            # Skip bars outside the trading window
            minutes_from_open = (current_time.hour - 9) * 60 + current_time.minute - 30
            minutes_to_close = 16 * 60 - (current_time.hour * 60 + current_time.minute)

            if (minutes_from_open < self.config.market_open_buffer_minutes or
                    minutes_to_close < self.config.market_close_buffer_minutes):
                # Force-close any open position 5 minutes before EOD
                if self.position and minutes_to_close < 5:
                    bars = data.iloc[max(0, i - 60):i + 1]
                    self._close_position(bars, "EndOfDay")
                continue

            # Build rolling indicator window (up to 60 bars)
            bars = data.iloc[max(0, i - 60):i + 1]
            indicators = self.signal_generator.calculate_indicators(bars)
            if not indicators:
                continue

            current_price = bars['close'].iloc[-1]

            # Store indicator snapshot for post-run analysis
            self.all_signals.append({
                'time': current_time,
                'price': current_price,
                'momentum': indicators.get('momentum', 0),
                'rsi': indicators.get('rsi', 50),
                'volume_ratio': indicators.get('volume_ratio', 1)
            })

            if self.position is None:
                if self._check_risk_limits():
                    signal_type, direction = self.signal_generator.generate_entry_signal(indicators, bars)
                    if signal_type:
                        self._open_position(symbol, current_time, current_price,
                                            signal_type, direction, indicators)

            else:
                self.position.bars_since_entry += 1

                low_price = bars['low'].iloc[-1]
                high_price = bars['high'].iloc[-1]

                # Update intra-trade high/low watermarks
                self.position.highest_price = max(self.position.highest_price, high_price)
                self.position.lowest_price = min(self.position.lowest_price, low_price)

                # 1. Dynamic stop-loss (may tighten as trade becomes profitable)
                effective_stop = self._get_dynamic_stop(self.position, current_price)
                if self.position.direction == 'long' and low_price <= effective_stop:
                    self._close_position_at_price(bars, effective_stop, "StopLoss")
                    continue

                # 2. Partial exits (only if enabled and not already fired)
                if (self.config.use_partial_exits and
                        not self.position.partial_1_done and
                        high_price >= self.position.first_target):
                    self._execute_partial_exit(bars, self.position.first_target, 1)

                if (self.config.use_partial_exits and
                        not self.position.partial_2_done and
                        high_price >= self.position.second_target):
                    self._execute_partial_exit(bars, self.position.second_target, 2)

                # 3. Full take-profit
                if high_price >= self.position.take_profit:
                    self._close_position_at_price(bars, self.position.take_profit, "TakeProfit")
                    continue

                # 4. Trailing stop (update, then check)
                self._update_trailing_stop(current_price)
                if self.position.trailing_stop_active:
                    if low_price <= self.position.trailing_stop_price:
                        self._close_position_at_price(bars, self.position.trailing_stop_price, "TrailingStop")
                        continue

                # 5. Signal-based exits
                holding_minutes = (current_time - self.position.entry_time).total_seconds() / 60
                should_exit, exit_reason = self.signal_generator.should_exit(
                    self.position, indicators, current_price, holding_minutes
                )
                if should_exit:
                    self._close_position(bars, exit_reason)

            if self.position:
                unrealized = (current_price - self.position.entry_price) * self.position.quantity
                self.equity_curve.append(self.current_capital + unrealized)
            else:
                self.equity_curve.append(self.current_capital)

        # Close any position still open at the end of the data
        if self.position:
            self._close_position(data.iloc[-60:], "BacktestEnd")

        logger.info(f"Signal stats for {symbol}: {self.signal_generator.signal_stats}")
        logger.info(f"Partial exits: {self.partial_exits_count}")

        return {
            'trades': self.trades,
            'signals': pd.DataFrame(self.all_signals),
            'equity_curve': pd.Series(self.equity_curve)
        }

    def _check_risk_limits(self) -> bool:
        """
        Return False (block new entries) if any daily risk limit is breached.

        Limits checked
        --------------
        • daily_pnl ≥ max_daily_loss_pct × current_capital
        • consecutive_losses ≥ max_consecutive_losses
        • daily_trades ≥ max_trades_per_day
        """
        if abs(self.daily_pnl) >= self.current_capital * self.config.max_daily_loss_pct:
            return False
        if self.consecutive_losses >= self.config.max_consecutive_losses:
            return False
        if self.daily_trades >= self.config.max_trades_per_day:
            return False
        return True

    def _open_position(self, symbol: str, entry_time: datetime, entry_price: float,
                       signal_type: str, direction: str, indicators: Dict):
        """
        Simulate opening a long position at the current bar.

        Slippage is added to entry_price to model real-world market-order
        execution. All ATR-based exit levels are calculated once at entry and
        stored on the Position object; entry_atr is used consistently throughout
        the trade so that exit distances don't drift as volatility changes.

        Parameters
        ----------
        symbol : str
        entry_time : datetime
        entry_price : float   Raw close price (slippage will be added)
        signal_type : str     Which strategy triggered this entry
        direction : str       "long"
        indicators : Dict     Output of calculate_indicators()
        """
        atr = indicators.get('atr', entry_price * 0.01)
        rsi = indicators.get('rsi', 50)

        shares = self.calculate_position_size(entry_price, atr)
        if shares == 0:
            return

        # Apply entry slippage
        entry_price *= (1 + self.config.slippage_bps / 10000)

        # Pre-compute all exit levels at entry
        stop_loss    = entry_price - (atr * self.config.stop_loss_atr)
        take_profit  = entry_price + (atr * self.config.take_profit_atr)
        first_target = entry_price + (atr * self.config.first_target_atr)
        second_target= entry_price + (atr * self.config.second_target_atr)

        commission = max(shares * self.config.commission_per_share, self.config.min_commission)

        self.position = Position(
            symbol=symbol,
            entry_time=entry_time,
            entry_price=entry_price,
            quantity=shares,
            original_quantity=shares,
            direction=direction,
            entry_signal=signal_type,
            stop_loss=stop_loss,
            take_profit=take_profit,
            first_target=first_target,
            second_target=second_target,
            highest_price=entry_price,
            lowest_price=entry_price,
            entry_atr=atr,
            entry_rsi=rsi,
            commission=commission,
            partial_1_done=False,
            partial_2_done=False,
            bars_since_entry=0
        )

        self.current_capital -= (entry_price * shares + commission)
        self.daily_trades += 1

        logger.debug(f"Opened {signal_type}: {symbol} @ {entry_price:.2f} x {shares}")

    def _get_dynamic_stop(self, position: Position, current_price: float) -> float:
        """
        Return a dynamically tightened stop price that improves on the initial
        static stop as the trade becomes profitable.

        Tightening schedule
        -------------------
        Unrealised profit > 3 %: stop moves to current_price − 1.5 ATR
                                    (locks in substantial profit)
        Unrealised profit > 1.5 %: stop moves to entry_price
                                    (break-even stop)
        Unrealised loss > 1.5 % + >20 bars since entry
                                  stop moves to entry − 1.5 ATR
                                    (give up on stagnant losing trade faster)
        Otherwise: use the original stop_loss

        The result is always the maximum of the tightened level and the
        original stop_loss, ensuring the stop never moves against the position.

        Parameters
        ----------
        position : Position
        current_price : float

        Returns
        -------
        float   Effective stop price for this bar.
        """
        if not position:
            return 0

        profit_pct = (current_price - position.entry_price) / position.entry_price

        if profit_pct > 0.03:
            return max(position.stop_loss, current_price - (position.entry_atr * 1.5))
        elif profit_pct > 0.015:
            return max(position.stop_loss, position.entry_price)   # break-even
        elif profit_pct < -0.015 and position.bars_since_entry > 20:
            return max(position.stop_loss, position.entry_price - (position.entry_atr * 1.5))

        return position.stop_loss

    def _execute_partial_exit(self, bars: pd.DataFrame, exit_price: float, partial_num: int = 1):
        """
        Sell a fraction of the open position to lock in intermediate profits.

        Partial 1 (at first_target)
          Sell 40 % of original_quantity at first_target price.
          Move stop-loss to entry_price (trade is now risk-free).

        Partial 2 (at second_target)
          Sell 30 % of original_quantity at second_target price.
          Move stop-loss to just below first_target (lock in partial profit).

        No-op if the relevant partial has already been executed or if the
        remaining quantity is insufficient to fill the partial.

        Parameters
        ----------
        bars : pd.DataFrame    Current bar (used for timestamp, not price)
        exit_price : float     Target price at which the partial exit fires
        partial_num : int      1 or 2
        """
        if not self.position:
            return

        if partial_num == 1 and not self.position.partial_1_done:
            exit_shares = int(self.position.original_quantity * 0.4)
            if exit_shares == 0 or exit_shares > self.position.quantity:
                return
            self.position.partial_1_done = True
            self.position.stop_loss = self.position.entry_price  # trade is now risk-free

        elif partial_num == 2 and not self.position.partial_2_done:
            exit_shares = int(self.position.original_quantity * 0.3)
            if exit_shares == 0 or exit_shares > self.position.quantity:
                return
            self.position.partial_2_done = True
            self.position.stop_loss = self.position.first_target * 0.98  # locks in partial profit

        else:
            return

        commission = max(exit_shares * self.config.commission_per_share, self.config.min_commission)
        self.position.quantity -= exit_shares
        self.current_capital += (exit_price * exit_shares - commission)
        self.partial_exits_count += 1

        logger.debug(f"Partial {partial_num}: {exit_shares} @ {exit_price:.2f}")

    def _update_trailing_stop(self, current_price: float):
        """
        Activate and ratchet the trailing stop for the open position.

        Activation: When unrealised profit (in ATR multiples) exceeds
        trailing_activation_atr, the trailing stop becomes active.

        Ratcheting: Each bar, the potential new stop is computed as:
          new_stop = current_price − (entry_atr × trailing_stop_atr)
        The actual trailing_stop_price is updated only if new_stop is higher
        (i.e. the stop never moves against the position).

        Parameters
        ----------
        current_price : float
        """
        if not self.position:
            return

        profit_atr = (current_price - self.position.entry_price) / self.position.entry_atr

        if profit_atr >= self.config.trailing_activation_atr and not self.position.trailing_stop_active:
            self.position.trailing_stop_active = True
            self.position.trailing_stop_price = current_price - (
                self.position.entry_atr * self.config.trailing_stop_atr
            )

        if self.position.trailing_stop_active:
            new_stop = current_price - (self.position.entry_atr * self.config.trailing_stop_atr)
            if new_stop > self.position.trailing_stop_price:
                self.position.trailing_stop_price = new_stop

    def _close_position(self, bars: pd.DataFrame, exit_reason: str):
        """
        Close the position at the most recent close price with exit slippage.

        Parameters
        ----------
        bars : pd.DataFrame    Rolling window; last row gives exit timestamp and price.
        exit_reason : str      Human-readable label stored in the Trade record.
        """
        if not self.position:
            return
        # Apply exit slippage (sell slightly below close)
        exit_price = bars['close'].iloc[-1] * (1 - self.config.slippage_bps / 10000)
        self._close_position_at_price(bars, exit_price, exit_reason)

    def _close_position_at_price(self, bars: pd.DataFrame, exit_price: float, exit_reason: str):
        """
        Record a trade closure at a specific price, updating capital and metrics.

        P&L accounting
        --------------
        The method reconstructs the full trade P&L including any partial exits
        that occurred before this final close:

          total_pnl =
            (partial_1_target − entry) × 40 % shares   [if partial 1 fired]
          + (partial_2_target − entry) × 30 % shares   [if partial 2 fired]
          + (exit_price − entry) × remaining shares

          net_pnl = total_pnl − total_commission

        Parameters
        ----------
        bars : pd.DataFrame    Used to extract exit_time from the bar index.
        exit_price : float
        exit_reason : str
        """
        if not self.position:
            return

        exit_time = bars.index[-1]
        commission = max(self.position.quantity * self.config.commission_per_share, self.config.min_commission)

        # Reconstruct full trade P&L including partial exits
        total_pnl = 0

        if self.position.partial_1_done:
            partial1_shares = int(self.position.original_quantity * 0.4)
            total_pnl += (self.position.first_target - self.position.entry_price) * partial1_shares

        if self.position.partial_2_done:
            partial2_shares = int(self.position.original_quantity * 0.3)
            total_pnl += (self.position.second_target - self.position.entry_price) * partial2_shares

        total_pnl += (exit_price - self.position.entry_price) * self.position.quantity

        # Sum all commission legs
        total_commission = self.position.commission + commission
        if self.position.partial_1_done:
            total_commission += max(
                int(self.position.original_quantity * 0.4) * self.config.commission_per_share,
                self.config.min_commission
            )
        if self.position.partial_2_done:
            total_commission += max(
                int(self.position.original_quantity * 0.3) * self.config.commission_per_share,
                self.config.min_commission
            )

        net_pnl = total_pnl - total_commission
        pnl_pct = net_pnl / (self.position.entry_price * self.position.original_quantity) * 100

        # Peak profit / peak loss during the trade
        max_profit = (self.position.highest_price - self.position.entry_price) * self.position.original_quantity
        max_loss = (self.position.lowest_price - self.position.entry_price) * self.position.original_quantity
        partials = sum([self.position.partial_1_done, self.position.partial_2_done])

        trade = Trade(
            symbol=self.position.symbol,
            entry_time=self.position.entry_time,
            exit_time=exit_time,
            direction=self.position.direction,
            entry_price=self.position.entry_price,
            exit_price=exit_price,
            quantity=self.position.original_quantity,
            pnl=net_pnl,
            pnl_pct=pnl_pct,
            commission=total_commission,
            holding_minutes=(exit_time - self.position.entry_time).total_seconds() / 60,
            entry_signal=self.position.entry_signal,
            exit_reason=exit_reason,
            max_profit=max_profit,
            max_loss=max_loss,
            partial_exits=partials,
            entry_rsi=self.position.entry_rsi
        )

        self.trades.append(trade)
        self.current_capital += (exit_price * self.position.quantity - commission)
        self.daily_pnl += net_pnl

        if net_pnl > 0:
            self.consecutive_losses = 0
        else:
            self.consecutive_losses += 1

        logger.debug(f"Closed {exit_reason}: P&L ${net_pnl:.2f} ({pnl_pct:.2f}%)")
        self.position = None



def load_historical_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Generate synthetic 1-minute OHLCV data for backtesting purposes.

    This replaces a live data feed so the backtest can run without an API key.
    The price process uses a regime-switching geometric Brownian motion:

      • Regime transitions occur with probability 0.2 % per bar.
      • Each regime is randomly assigned: "up" (40 %), "down" (30 %),
        or "range" (30 %).
      • Within a regime, each bar's return = drift + N(0, σ) + occasional jump.
      • Volume is log-normal, scaled up when absolute returns are large
        (simulates volume–volatility correlation).

    The per-symbol random seed is deterministic (derived from the ticker
    characters), so results are reproducible across runs.

    Parameters
    ----------
    symbol : str     Used only to set the random seed.
    start_date : str  "YYYY-MM-DD"
    end_date : str    "YYYY-MM-DD"

    Returns
    -------
    pd.DataFrame
        Columns: open, high, low, close, volume
        Indexed by 1-minute timestamps (market hours only, weekdays only).
    """
    # Build a 1-minute datetime index (market hours only, weekdays only)
    dates = pd.date_range(start=start_date, end=end_date, freq='1min')
    dates = dates[(dates.time >= time(9, 30)) & (dates.time <= time(16, 0))]
    dates = dates[dates.weekday < 5]

    n = len(dates)

    # Deterministic seed: same symbol always produces the same data
    seed = sum(ord(c) for c in symbol) + 42
    np.random.seed(seed)

    returns = []
    trend_state = 'up'
    trend_strength = 0.0002
    volatility = 0.002

    for i in range(n):
        # Regime transition (rare)
        if np.random.random() < 0.002:
            trend_state = np.random.choice(['up', 'down', 'range'], p=[0.4, 0.3, 0.3])
            trend_strength = np.random.uniform(0.0001, 0.0003)
            volatility = np.random.uniform(0.0015, 0.0025)

        drift = {'up': trend_strength, 'down': -trend_strength, 'range': 0}[trend_state]
        noise = np.random.normal(0, volatility)

        # Rare price jumps (~0.1 % probability, ±0.5–1 %)
        if np.random.random() < 0.001:
            noise += np.random.choice([-1, 1]) * np.random.uniform(0.005, 0.01)

        returns.append(drift + noise)

    returns = np.array(returns)
    price = 100 * np.exp(np.cumsum(returns))   # starting price = $100

    data = pd.DataFrame({
        'timestamp': dates,
        'open': price * (1 + np.random.normal(0, 0.001, n)),
        'high': price * (1 + np.abs(np.random.normal(0, 0.003, n))),
        'low': price * (1 - np.abs(np.random.normal(0, 0.003, n))),
        'close': price,
        # Volume positively correlated with absolute returns (realistic behaviour)
        'volume': np.random.lognormal(13, 0.5, n) * (1 + np.abs(returns) * 50)
    })

    data.set_index('timestamp', inplace=True)
    return data



def analyze_results(trades: List[Trade], equity_curve: pd.Series, initial_capital: float) -> Dict:
    """
    Compute a comprehensive set of performance statistics from a list of trades.

    Statistics returned
    -------------------
    Total Return      : (final_equity − initial_capital) / initial_capital
    Sharpe Ratio      : annualised Sharpe of the equity-curve returns
    Max Drawdown      : maximum peak-to-trough decline (%)
    Total Trades      : count
    Win Rate          : winning trades / total trades (%)
    Avg Win / Avg Loss: mean dollar P&L of winners and losers
    Win/Loss Ratio    : |avg_win / avg_loss|
    Profit Factor     : gross_profit / gross_loss
    Avg Holding       : mean holding period in minutes
    Trades w/ Partials: % of trades that had at least one partial exit
    Entry Signals     : trade count by strategy type
    Exit Reasons      : trade count by exit condition

    Parameters
    ----------
    trades : List[Trade]
    equity_curve : pd.Series   Portfolio value at each bar
    initial_capital : float

    Returns
    -------
    dict with string keys mapping to formatted strings or dicts.
    """
    if not trades:
        return {'error': 'No trades executed'}

    trades_df = pd.DataFrame([asdict(t) for t in trades])

    # Return
    total_return = (equity_curve.iloc[-1] - initial_capital) / initial_capital * 100

    # Sharpe ratio (annualised, assuming 252 trading days × ~390 bars/day)
    returns = equity_curve.pct_change().dropna()
    sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0

    # Win / loss breakdown
    winning_trades = trades_df[trades_df['pnl'] > 0]
    losing_trades = trades_df[trades_df['pnl'] <= 0]

    win_rate = len(winning_trades) / len(trades_df) * 100
    avg_win = winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0
    avg_loss = losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0

    # Profit factor
    gross_profit = winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0
    gross_loss = abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 1
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

    # Max drawdown
    equity_peaks = equity_curve.expanding().max()
    max_drawdown = ((equity_curve - equity_peaks) / equity_peaks * 100).min()

    # Partial exit utilisation
    trades_with_partials = trades_df[trades_df['partial_exits'] > 0]
    partial_rate = len(trades_with_partials) / len(trades_df) * 100 if len(trades_df) > 0 else 0

    return {
        'Total Return': f'{total_return:.2f}%',
        'Sharpe Ratio': f'{sharpe:.2f}',
        'Max Drawdown': f'{max_drawdown:.2f}%',
        'Total Trades': len(trades_df),
        'Win Rate': f'{win_rate:.1f}%',
        'Avg Win': f'${avg_win:.2f}',
        'Avg Loss': f'${avg_loss:.2f}',
        'Win/Loss Ratio': f'{abs(avg_win / avg_loss):.2f}' if avg_loss != 0 else 'N/A',
        'Profit Factor': f'{profit_factor:.2f}',
        'Avg Holding': f"{trades_df['holding_minutes'].mean():.1f} min",
        'Trades w/ Partials': f'{partial_rate:.1f}%',
        'Entry Signals': trades_df['entry_signal'].value_counts().to_dict(),
        'Exit Reasons': trades_df['exit_reason'].value_counts().to_dict()
    }



def main():
    """
    Run the full backtest pipeline:

      1. Instantiate OptimizedConfig (defaults to 5 symbols, Q1 2024).
      2. For each symbol: generate synthetic data, run the engine, print stats.
      3. Aggregate all trades and print combined performance.
      4. Produce a 6-panel matplotlib report and save to PNG.

    Charts produced
    ---------------
    • Equity Curves       — portfolio value over time, per symbol
    • P&L Distribution    — histogram of trade P&L with mean line
    • Cumulative P&L      — running total of all realised P&L
    • Avg P&L by Signal   — bar chart showing which strategy earns the most
    • Exit Reason Dist.   — bar chart of why trades were closed
    • Cumulative Win Rate — win rate as it evolves over the trade sequence
    """
    print("\n" + "=" * 60)
    print("OPTIMIZED TRADING BACKTEST SYSTEM V3")
    print("=" * 60)

    config = OptimizedConfig()
    all_results = []

    for symbol in config.symbols:
        print(f"\nTesting {symbol}...")

        data = load_historical_data(symbol, config.start_date, config.end_date)
        engine = OptimizedBacktestEngine(config)
        results = engine.run_backtest(data, symbol)

        if results['trades']:
            analysis = analyze_results(results['trades'], results['equity_curve'], config.initial_capital)
            print(f"  Trades: {len(results['trades'])}")
            print(f"  Return: {analysis['Total Return']}")
            print(f"  Sharpe: {analysis['Sharpe Ratio']}")
            print(f"  Win Rate: {analysis['Win Rate']}")
            print(f"  Profit Factor: {analysis['Profit Factor']}")
        else:
            print(f"  No trades executed")
            analysis = {'error': 'No trades'}

        all_results.append({
            'symbol': symbol,
            'trades': results['trades'],
            'equity_curve': results['equity_curve'],
            'analysis': analysis
        })

    all_trades = []
    for r in all_results:
        all_trades.extend(r['trades'])

    if all_trades:
        # Use the symbol with the most bars as a proxy for the combined equity timeline
        best_equity = max(all_results, key=lambda x: len(x['equity_curve']))['equity_curve']
        combined_analysis = analyze_results(all_trades, best_equity, config.initial_capital)

        print("\n" + "=" * 60)
        print("COMBINED PERFORMANCE")
        print("=" * 60)
        for key, value in combined_analysis.items():
            print(f"  {key}: {value}")

        plt.figure(figsize=(15, 10))

        # Panel 1: Equity curves
        plt.subplot(2, 3, 1)
        for r in all_results:
            if len(r['equity_curve']) > 0:
                plt.plot(r['equity_curve'].values, label=r['symbol'], linewidth=2)
        plt.title('Equity Curves', fontsize=12, fontweight='bold')
        plt.xlabel('Time')
        plt.ylabel('Portfolio Value ($)')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)

        # Panel 2: P&L distribution
        plt.subplot(2, 3, 2)
        trades_df = pd.DataFrame([asdict(t) for t in all_trades])
        trades_df['pnl'].hist(bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        plt.axvline(0, color='red', linestyle='--', alpha=0.5)
        plt.axvline(trades_df['pnl'].mean(), color='green', linestyle='--',
                    label=f"Mean: ${trades_df['pnl'].mean():.2f}")
        plt.title('P&L Distribution', fontsize=12, fontweight='bold')
        plt.xlabel('P&L ($)')
        plt.ylabel('Frequency')
        plt.legend(fontsize=8)

        # Panel 3: Cumulative P&L
        plt.subplot(2, 3, 3)
        cumulative_pnl = trades_df['pnl'].cumsum()
        plt.plot(cumulative_pnl.values, linewidth=2, color='darkgreen')
        plt.fill_between(range(len(cumulative_pnl)), 0, cumulative_pnl.values,
                         alpha=0.3, color='lightgreen')
        plt.title('Cumulative P&L', fontsize=12, fontweight='bold')
        plt.xlabel('Trade Number')
        plt.ylabel('Cumulative P&L ($)')
        plt.grid(True, alpha=0.3)

        # Panel 4: Average P&L by signal type
        plt.subplot(2, 3, 4)
        signal_means = trades_df.groupby('entry_signal')['pnl'].mean()
        colors = ['green' if x > 0 else 'red' for x in signal_means.values]
        signal_means.plot(kind='bar', color=colors)
        plt.title('Avg P&L by Signal Type', fontsize=12, fontweight='bold')
        plt.ylabel('Average P&L ($)')
        plt.xticks(rotation=45)

        # Panel 5: Exit reason distribution (green = profitable, red = loss)
        plt.subplot(2, 3, 5)
        exit_counts = trades_df['exit_reason'].value_counts()
        colors = ['green' if 'Profit' in x or 'Trailing' in x else 'red' if 'Loss' in x else 'blue'
                  for x in exit_counts.index]
        exit_counts.plot(kind='bar', color=colors)
        plt.title('Exit Reason Distribution', fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, fontsize=8)

        # Panel 6: Cumulative win rate
        plt.subplot(2, 3, 6)
        trades_df['cumulative_win_rate'] = (trades_df['pnl'] > 0).expanding().mean() * 100
        plt.plot(trades_df['cumulative_win_rate'].values, linewidth=2, color='purple')
        plt.axhline(50, color='gray', linestyle='--', alpha=0.5)
        plt.title('Cumulative Win Rate', fontsize=12, fontweight='bold')
        plt.xlabel('Trade Number')
        plt.ylabel('Win Rate (%)')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('optimized_backtest_v3.png', dpi=100)
        plt.show()

        print(f"\nResults saved to optimized_backtest_v3.png")
        print(f"Total trades: {len(all_trades)}")
        print(f"Final capital: ${best_equity.iloc[-1]:.2f}")


if __name__ == "__main__":
    main()